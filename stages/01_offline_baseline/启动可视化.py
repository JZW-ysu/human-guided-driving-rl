"""双击打开只读可视化网页，不启动训练或重新评估。"""
from pathlib import Path
import importlib.util
import os
import subprocess
import sys


def launch(port=8501, headless=False):
    root = Path(__file__).resolve().parent
    python = Path(sys.executable)
    candidates=[root/'.venv/Scripts/python.exe',root/'.venv/bin/python',
                root.parent/'.interaction_runtime/Scripts/python.exe']
    preferred=next((p for p in candidates if p.exists()),python)
    if preferred.resolve()!=python.resolve():
        return subprocess.call([str(preferred),str(__file__),'--port',str(port),
                                *(['--headless'] if headless else [])])
    if not all(importlib.util.find_spec(m) for m in ('streamlit','plotly')):
        raise SystemExit('请先安装依赖：python -m pip install -r requirements.txt')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', STREAMLIT_BROWSER_GATHER_USAGE_STATS='false')
    return subprocess.call([str(python),'-m','streamlit','run',str(root/'dashboard.py'),
        '--server.address','127.0.0.1','--server.port',str(port),
        '--server.headless',str(headless).lower(),'--browser.gatherUsageStats','false'],cwd=root,env=env)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8501)
    parser.add_argument('--headless',action='store_true')
    args=parser.parse_args()
    raise SystemExit(launch(args.port,args.headless))
