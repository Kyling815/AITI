"""Persist actual dedicated test stdout as NEW Phase10 software evidence."""
import argparse
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    with Path(args.output).open('x',encoding='utf-8') as stream:
        stream.write('post_test_development=true;Phase10 software-only tests;no canonical TEST quality;no full run\n');stream.flush()
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-m','pytest','tests/test_mock_multiseed512.py','-q'],
            cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=False)
    print(Path(args.output).read_text(encoding='utf-8'));sys.exit(result.returncode)
