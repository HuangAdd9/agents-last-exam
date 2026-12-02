"""Guest startup must not need the host's asynchronous download dependency."""
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("module", [
    "ale_run.executors._sandbox_entry", "ale_run.agents.claude_code.deployer",
])
def test_guest_modules_import_without_httpx_or_package_installation(module):
    code = r'''
import importlib
import importlib.abc
import subprocess
import sys

class MissingHttpx(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'httpx':
            raise ModuleNotFoundError("No module named 'httpx'", name='httpx')

def forbidden(*args, **kwargs):
    raise AssertionError('Guest module import must not install dependencies or spawn commands')

sys.meta_path.insert(0, MissingHttpx())
subprocess.check_call = subprocess.run = subprocess.Popen = forbidden
importlib.import_module(sys.argv[1])
assert 'httpx' not in sys.modules
try:
    import httpx
except ModuleNotFoundError:
    print('GUEST_IMPORT_OK_WITHOUT_HTTPX')
else:
    raise AssertionError('The missing-dependency fixture did not block httpx')
'''
    result = subprocess.run(
        [sys.executable, "-c", code, module], cwd=Path(__file__).resolve().parents[2],
        check=False, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "GUEST_IMPORT_OK_WITHOUT_HTTPX" in result.stdout
