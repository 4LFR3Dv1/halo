import os
from pyproject_hooks import BuildBackendHookCaller
def test_scoped(tmp_path):
    (tmp_path/"demo.py").write_text("import os\ndef get_requires_for_build_wheel(config_settings=None): return [os.environ.get('CELL_DEMO','missing')]\n")
    opts={"CELL_DEMO":"alpha","_PYPROJECT_HOOKS_BUILD_BACKEND":"wrong"}
    before=os.environ.get("CELL_DEMO")
    a=BuildBackendHookCaller(str(tmp_path),"demo",backend_path=["."],backend_env=opts)
    opts["CELL_DEMO"]="changed"
    assert a.get_requires_for_build_wheel()==["alpha"]
    assert os.environ.get("CELL_DEMO")==before
    b=BuildBackendHookCaller(str(tmp_path),"demo",backend_path=["."])
    assert b.get_requires_for_build_wheel()==[before or "missing"]
