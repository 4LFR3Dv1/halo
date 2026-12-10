import click,pytest
from click.testing import CliRunner
@pytest.mark.parametrize("flag",[False,True])
def test_cli(flag):
    @click.command()
    @click.option("--kind",type=click.Choice(["Mixed","Other"],case_sensitive=False,strip_whitespace=flag))
    def cmd(kind): click.echo(kind)
    r=CliRunner().invoke(cmd,["--kind"," mixed "])
    if flag: assert r.exit_code==0 and r.output=="Mixed\n"
    else: assert r.exit_code==2 and "Invalid value" in r.output
def test_default():
    with pytest.raises(click.BadParameter): click.Choice(["A"]).convert(" A ",None,None)
