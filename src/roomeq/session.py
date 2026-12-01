"""Locate the audio session that roomeq plays test signals into.

roomeq runs as the system user ``roomeq``, but on HiFiBerry OS the audio
server (PipeWire and pipewire-pulse) runs in the session of the player user
named in /etc/hifiberry.user. Its sockets live in that user's runtime
directory, /run/user/<uid>. ALSA's ``default`` device (the PipeWire plugin)
and libpulse (SoX's ``play``) find them through XDG_RUNTIME_DIR, which a
system service does not have. Without it every test signal is written
nowhere and the measurement records only room noise.

The roomeq-session-access user service grants ``roomeq`` traversal of that
directory each time the session starts; this module points roomeq at it.
With aas, clients reach /run/aas through the system-wide configuration and
the variable is not used.
"""

import logging
import os
import pwd

logger = logging.getLogger(__name__)

HIFIBERRY_USER_FILE = "/etc/hifiberry.user"


def session_user(path: str = HIFIBERRY_USER_FILE):
    """Return the player user named in /etc/hifiberry.user, or None."""
    try:
        with open(path) as f:
            for line in f:
                name = line.strip()
                if name and not name.startswith("#"):
                    return name
    except OSError:
        pass
    return None


def session_runtime_dir(path: str = HIFIBERRY_USER_FILE):
    """Return /run/user/<uid> of the player user, or None if there is none."""
    name = session_user(path)
    if not name:
        return None
    try:
        uid = pwd.getpwnam(name).pw_uid
    except KeyError:
        logger.warning(f"Player user {name!r} from {path} does not exist")
        return None
    return f"/run/user/{uid}"


def configure_session_environment(environ=os.environ, path: str = HIFIBERRY_USER_FILE):
    """Set XDG_RUNTIME_DIR to the player user's runtime directory.

    An XDG_RUNTIME_DIR that is already set is kept, so a manual run from a
    login shell keeps working. Returns the directory in use, or None.
    """
    current = environ.get("XDG_RUNTIME_DIR")
    if current:
        return current

    runtime_dir = session_runtime_dir(path)
    if runtime_dir is None:
        logger.info("No player user configured; test signals use the default audio setup")
        return None

    environ["XDG_RUNTIME_DIR"] = runtime_dir
    # The directory may not exist yet at boot; the session creates it later
    # and the path is fixed, so only report it here.
    if not os.access(runtime_dir, os.X_OK):
        logger.warning(
            f"Cannot enter {runtime_dir} yet; test signals will be silent until the "
            "player session has started and granted roomeq access"
        )
    logger.info(f"Playing test signals into the audio session at {runtime_dir}")
    return runtime_dir
