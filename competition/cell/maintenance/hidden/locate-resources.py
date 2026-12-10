from pathlib import Path
import pytest
from platformdirs.unix import Unix

@pytest.mark.parametrize("kind",["config","data"])
def test_precedence(kind,tmp_path,monkeypatch):
    home,site,second = [tmp_path / v for v in ("home","site","later")]
    monkeypatch.setenv("XDG_"+kind.upper()+"_HOME", str(home))
    monkeypatch.setenv("XDG_"+kind.upper()+"_DIRS", str(site)+":"+str(second))
    dirs=Unix("app",multipath=True,ensure_exists=True,use_site_for_root=False)
    lookup=getattr(dirs,"find_"+kind+"_alternative")
    assert lookup(iter([])) is None
    assert lookup(["new","legacy"]) is None
    assert not home.exists() and not site.exists() and not second.exists()
    (site/"app").mkdir(parents=True)
    (site/"app/new").write_text("site")
    (home/"app").mkdir(parents=True)
    legacy=home/"app/old";legacy.write_text("user")
    nested=home/"app/new";nested.mkdir()
    assert lookup(iter([Path("new"),"old"]))==legacy
    nested.rmdir(); nested.write_text("new")
    assert lookup(["new","old"])==nested
    inner=home/"app/sub/file";inner.parent.mkdir();inner.write_text("inner")
    assert lookup([Path("sub/file")])==inner
    assert dirs.ensure_exists
    assert getattr(dirs,"find_"+kind+"_file")("old")==legacy

@pytest.mark.parametrize("name",["",".",Path("."),"/absolute","a/../b","../x"])
def test_late_validation(name,tmp_path,monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME",str(tmp_path))
    (tmp_path/"app").mkdir();(tmp_path/"app/good").touch()
    d=Unix("app",use_site_for_root=False)
    with pytest.raises(ValueError): d.find_config_alternative(iter(["good",name]))

@pytest.mark.parametrize("names",["file",Path("file")])
def test_bare_name(names):
    with pytest.raises(TypeError): Unix("app").find_data_alternative(names)
