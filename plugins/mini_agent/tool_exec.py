"""Drop identity using the worker's Python, then replace this PID with a tool."""

from __future__ import annotations

import ctypes
import json
import os
import pwd
import sys


def main() -> None:
    username, encoded_env, *command = sys.argv[1:]
    account = pwd.getpwnam(username)
    environment = json.loads(encoded_env)
    # Prevent an executed setuid binary from recovering the worker's privileges.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS")
    os.initgroups(account.pw_name, account.pw_gid)
    os.setgid(account.pw_gid)
    os.setuid(account.pw_uid)
    os.execvpe(command[0], command, environment)


if __name__ == "__main__":
    main()
