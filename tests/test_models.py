from mcpify.config import Settings
from mcpify.models import Chunk


def test_chunk_id_is_stable_for_same_doc_and_position():
    a = Chunk.make(doc_id="d1", source_id="s1", title="T", section="S", text="x", uri="u", position=0)
    b = Chunk.make(doc_id="d1", source_id="s1", title="T", section="S", text="x", uri="u", position=0)
    assert a.chunk_id == b.chunk_id


def test_chunk_id_depends_only_on_doc_id_and_position():
    a = Chunk.make(doc_id="d1", source_id="s1", title="T", section="S", text="x", uri="u", position=0)
    b = Chunk.make(doc_id="d1", source_id="s2", title="Other", section="Z", text="changed", uri="v", position=0)
    c = Chunk.make(doc_id="d1", source_id="s1", title="T", section="S", text="x", uri="u", position=1)
    d = Chunk.make(doc_id="d2", source_id="s1", title="T", section="S", text="x", uri="u", position=0)
    assert a.chunk_id == b.chunk_id
    assert len({a.chunk_id, c.chunk_id, d.chunk_id}) == 3


def test_settings_derive_paths_from_data_dir(tmp_path):
    s = Settings(data_dir=tmp_path)
    assert s.index_dir == tmp_path / "index"
    assert s.db_path == tmp_path / "mcpify.db"
    assert s.embedding_model_path == tmp_path / "models" / "embedding"


def test_settings_read_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("MCPIFY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MCPIFY_EMBEDDING_MODEL_PATH", str(tmp_path / "m"))
    s = Settings.from_env()
    assert s.data_dir == tmp_path
    assert s.index_dir == tmp_path / "index"
    assert s.embedding_model_path == tmp_path / "m"
