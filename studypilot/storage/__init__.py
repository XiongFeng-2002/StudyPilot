"""存储层：五张表的建表与 CRUD。

表：materials / transcript_segments / frames / frame_groups / agent_trace。
职责：建表、按 material_id 的读写封装、材料清单查询（按 last_active_at 倒序）。
不做什么：不做向量与检索（kb/），不做删除级联的业务规则。
"""
