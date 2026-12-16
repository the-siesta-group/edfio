"""Build the optional native module only when requested."""

import os
import shlex
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class NativeBuild(BuildHookInterface):
    """Keep the default wheel platform-independent."""

    def initialize(self, version, build_data):
        """Compile for the current interpreter and platform."""
        if os.environ.get("EDFIO_NATIVE") != "1":
            return
        self.tmp = TemporaryDirectory()
        module = "_native" + sysconfig.get_config_var("EXT_SUFFIX")
        output = Path(self.tmp.name) / module
        compiler = shlex.split(os.environ.get("CC") or sysconfig.get_config_var("CC"))
        flags = (
            ["-bundle", "-undefined", "dynamic_lookup"]
            if sys.platform == "darwin"
            else ["-shared"]
        )
        subprocess.run(
            [
                *compiler,
                *flags,
                "-O3",
                "-fPIC",
                "-pthread",
                "-ffp-contract=off",
                "-I" + sysconfig.get_path("include"),
                "native.c",
                "-lm",
                "-o",
                str(output),
            ],
            check=True,
        )
        build_data.update(pure_python=False, infer_tag=True)
        build_data["force_include"][str(output)] = "edfio/" + module

    def finalize(self, version, build_data, artifact_path):
        """Remove the temporary build directory."""
        if hasattr(self, "tmp"):
            self.tmp.cleanup()
