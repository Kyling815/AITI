"""Restricted full collection, explicit SKIPs; all permitted cases run unchanged."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5];sys.path.insert(0,str(ROOT))
from scripts.check_phase0_baseline import isolated_environment


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--collect-only',action='store_true');a=p.parse_args()
    with TemporaryDirectory(prefix='fabric-phase11-no-test-regression-') as temporary:
        env={**os.environ,**isolated_environment(Path(temporary)),
            'PHASE11_NO_TEST_POLICY':str(HERE/'policy.json'),'PYTHONPATH':str(HERE)+os.pathsep+str(ROOT)}
        args=[sys.executable,'-m','pytest','-p','phase11_no_test_plugin','-q','-rs']
        if a.collect_only:args+=['--collect-only']
        else:args+=['--junitxml='+str(HERE/'junit.xml')]
        name='collection.log' if a.collect_only else 'regression.log'
        with (HERE/name).open('x',encoding='utf-8') as log:
            result=subprocess.run(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    print(f'PHASE11 RESTRICTED REGRESSION returncode={result.returncode}; collect_only={a.collect_only}',flush=True)
    sys.exit(result.returncode)
