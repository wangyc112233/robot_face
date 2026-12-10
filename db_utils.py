"""
SQLite 人脸特征库
==================
表结构 faces：
  id              自增主键
  name            身份标签（唯一，同名视为同一人）
  feature         float32 特征向量（BLOB，长度 = feature_dim * 4）
  feature_dim     特征维度（facenet 为 512）
  feature_version 特征口径版本（见下方说明）
  timestamp       入库时间

关于 feature_version
--------------------
v1：早期实现直接把 0~255 的原始像素送进 facenet（缺少标准归一化）。
v2：改为 facenet 官方预处理 (img - 127.5) / 128.0，识别鲁棒性更好。

两种口径算出的向量不在同一个特征空间，混在一张表里比对会得到无意义的结果。
因此每次比对只取「当前版本」的记录，旧记录原样保留（不删数据），
重新录入一次即自动升级到当前版本。旧库迁移用 ALTER TABLE 追加列实现，
不再 DROP TABLE 重建（旧实现会直接清空已录入的人脸）。
"""

import os
import time
import sqlite3
import numpy as np

# 当前特征计算口径，与 face_recognition.FaceRecognition 的实现保持同步
FEATURE_VERSION = 2

_SCHEMA = '''
    CREATE TABLE IF NOT EXISTS faces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        feature BLOB NOT NULL,
        feature_dim INTEGER NOT NULL,
        feature_version INTEGER NOT NULL DEFAULT 1,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
'''


class FaceFeatureDB:
    def __init__(self, db_path=None):
        if db_path is None:
            db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'face_database.db')
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path)
        self._create_table()

    # ---------- 建表与迁移 ----------
    def _create_table(self):
        cursor = self.conn.cursor()
        cursor.execute(_SCHEMA)
        cols = [row[1] for row in cursor.execute('PRAGMA table_info(faces)').fetchall()]

        # 旧库缺少 feature_dim：追加列，再按 BLOB 长度回填（512 维 float32 = 2048 字节）
        if 'feature_dim' not in cols:
            print("检测到旧版数据库结构（缺少 feature_dim），正在追加列并回填...")
            cursor.execute('ALTER TABLE faces ADD COLUMN feature_dim INTEGER NOT NULL DEFAULT 512')
            cursor.execute('UPDATE faces SET feature_dim = length(feature) / 4 '
                           'WHERE feature_dim IS NULL OR feature_dim <= 0')

        # 旧库缺少 feature_version：追加列，历史数据一律视为 v1
        if 'feature_version' not in cols:
            cursor.execute('ALTER TABLE faces ADD COLUMN feature_version INTEGER NOT NULL DEFAULT 1')

        self.conn.commit()
        cursor.close()

    # ---------- 写入 ----------
    def save_feature(self, feature, name, version=FEATURE_VERSION):
        """保存一条特征。同名记录已存在时返回 None（由调用方决定是否先删除）。"""
        try:
            if not isinstance(feature, np.ndarray):
                raise ValueError("Feature must be a numpy array.")
            if feature.ndim != 2 or feature.shape[0] != 1 or feature.shape[1] < 128:
                raise ValueError("Feature must be 2D with shape (1, N), N >= 128.")

            feature_blob = feature.astype(np.float32).tobytes()
            timestamp = time.strftime('%Y-%m-%d %H:%M:%S')

            cursor = self.conn.cursor()
            # 只判当前口径是否重复：同名旧口径记录由下面 INSERT 之后的 DELETE 覆盖
            cursor.execute('SELECT id FROM faces WHERE name = ? AND feature_version = ?',
                           (name, version))
            exists = cursor.fetchone()
            cursor.close()
            if exists:
                print(f"Face with name '{name}' (v{version}) already exists in the database.")
                return None

            cursor = self.conn.cursor()
            cursor.execute('''
                INSERT INTO faces (name, feature, feature_dim, feature_version, timestamp)
                VALUES (?, ?, ?, ?, ?)
            ''', (name, feature_blob, feature.shape[1], version, timestamp))
            # 同名记录保留最新口径的一份，避免同一个人残留旧版本行
            cursor.execute('DELETE FROM faces WHERE name = ? AND feature_version <> ?',
                           (name, version))
            self.conn.commit()
            record_id = cursor.lastrowid
            cursor.close()
            print(f"Saved face '{name}' (v{version}) to the database.")
            return record_id
        except Exception as exc:
            print(f"Error saving face to database: {exc}")
            return None

    # ---------- 读取 ----------
    def get_all_features(self, version=FEATURE_VERSION):
        """返回 (特征矩阵 (N, dim), 记录信息列表)。

        version 默认为当前口径，旧版本特征会被跳过，避免跨空间比对。
        version=None 表示不加过滤（仅用于统计/管理）。
        """
        cursor = self.conn.cursor()
        if version is None:
            cursor.execute('SELECT id, name, feature, feature_dim FROM faces')
        else:
            cursor.execute('SELECT id, name, feature, feature_dim FROM faces '
                           'WHERE feature_version = ?', (version,))
        rows = cursor.fetchall()
        cursor.close()

        features, info_list = [], []
        for record_id, name, feature_blob, dim in rows:
            try:
                features.append(np.frombuffer(feature_blob, dtype=np.float32).reshape(1, dim))
                info_list.append({"id": record_id, "name": name})
            except Exception as exc:
                print(f"Error processing record ID {record_id}: {exc}")
                continue

        if features:
            return np.vstack(features), info_list
        return None, None

    def list_records(self, version=FEATURE_VERSION):
        """列出记录元信息（不含特征本体），供“特征库”面板展示。"""
        cursor = self.conn.cursor()
        if version is None:
            cursor.execute('SELECT id, name, feature_dim, feature_version, timestamp '
                           'FROM faces ORDER BY id')
        else:
            cursor.execute('SELECT id, name, feature_dim, feature_version, timestamp '
                           'FROM faces WHERE feature_version = ? ORDER BY id', (version,))
        rows = cursor.fetchall()
        cursor.close()
        return [{"id": r[0], "name": r[1], "dim": r[2], "version": r[3], "timestamp": r[4]}
                for r in rows]

    def count_legacy(self):
        """统计非当前口径的历史记录条数（需重新录入才能参与识别）。"""
        cursor = self.conn.cursor()
        cursor.execute('SELECT count(*) FROM faces WHERE feature_version <> ?', (FEATURE_VERSION,))
        n = cursor.fetchone()[0]
        cursor.close()
        return int(n)

    def count_all(self):
        cursor = self.conn.cursor()
        cursor.execute('SELECT count(*) FROM faces')
        n = cursor.fetchone()[0]
        cursor.close()
        return int(n)

    # ---------- 删除 ----------
    def delete_by_name(self, name):
        cursor = self.conn.cursor()
        cursor.execute('DELETE FROM faces WHERE name = ?', (name,))
        self.conn.commit()
        deleted = cursor.rowcount
        cursor.close()
        print(f"Deleted {deleted} record(s) named '{name}'.")
        return deleted

    def delete_by_id(self, record_id):
        cursor = self.conn.cursor()
        cursor.execute('DELETE FROM faces WHERE id = ?', (record_id,))
        self.conn.commit()
        deleted = cursor.rowcount
        cursor.close()
        return deleted

    def close(self):
        try:
            self.conn.close()
        except Exception:
            pass


face_db = FaceFeatureDB()
