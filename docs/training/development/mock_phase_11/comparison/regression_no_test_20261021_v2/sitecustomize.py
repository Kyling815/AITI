"""Temporary PYTHONPATH only; never installed into any project virtualenv."""
import os
if os.environ.get('PHASE11_NO_TEST_POLICY'):
    try:
        from no_test_guard import install
        install()
    except BaseException:
        import sys
        sys.stderr.write('Phase11 strict TEST policy initialization failed; refusing unguarded process.\n')
        os._exit(88)
