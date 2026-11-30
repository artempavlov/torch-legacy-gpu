import os
from pathlib import Path
import sys
import tempfile
import subprocess
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build
import plan


class ReliabilityTests(unittest.TestCase):
    def test_planner_can_read_draft_release_completion_markers(self):
        workflow = (ROOT / '.github/workflows/build.yml').read_text()
        planner = workflow.split('  plan:\n', 1)[1].split('  build:\n', 1)[0]
        self.assertIn('contents: write', planner)

    def test_pending_batches_are_small_and_keep_retry_order(self):
        rows = [{'id': str(i)} for i in range(226)]
        self.assertEqual(plan.build_batch(rows), rows[:4])
        self.assertEqual(plan.build_batch(rows[3:]), rows[3:7])
        self.assertEqual(plan.build_batch([]), [])

    def test_targeted_build_is_not_hidden_by_batch_limit(self):
        row = {'id': 'explicit-target'}
        self.assertEqual(plan.build_batch([row]), [row])

    def test_free_threaded_audio_does_not_link_the_gil_python_library(self):
        (ROOT / '.tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / '.tmp') as directory:
            source = Path(directory)
            (source / 'cmake').mkdir()
            helper = source / 'cmake/TorchAudioHelper.cmake'
            helper.write_text('set (Python3_FIND_ABI "ANY" "ANY" "ANY" "ANY")\n')
            build.patch_audio_free_threaded(source)
            self.assertIn('"ANY" "ANY" "ANY" "ON"', helper.read_text())
            self.assertNotIn('"ANY" "ANY" "ANY" "ANY"', helper.read_text())
            self.assertIn('add_compile_definitions(Py_GIL_DISABLED=1)', helper.read_text())
            with self.assertRaisesRegex(RuntimeError, 'ABI'):
                build.patch_audio_free_threaded(source)

    def test_cuda13_windows_uses_conforming_host_preprocessor(self):
        with patch.object(build.sys, 'platform', 'win32'), patch.dict(os.environ, {'CL': '/existing'}, clear=True):
            env = build.windows_compiler_environment({'cuda': '13.2.0'})
        self.assertIn('/Zc:preprocessor', env['CL'])
        self.assertIn('/existing', env['CL'])
        self.assertIn('-Xcompiler=/Zc:preprocessor', env['NVCC_APPEND_FLAGS'])

    def test_legacy_cuda_does_not_receive_new_compiler_flags(self):
        with patch.object(build.sys, 'platform', 'win32'):
            self.assertEqual(build.windows_compiler_environment({'cuda': '10.2.89'}), {})
        with patch.object(build.sys, 'platform', 'linux'):
            self.assertEqual(build.windows_compiler_environment({'cuda': '13.2.0'}), {})

    def test_modern_backend_installs_its_declared_requirements_and_avoids_temp_isolation(self):
        (ROOT / '.tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / '.tmp') as directory:
            source = Path(directory)
            (source / 'pyproject.toml').write_text('[build-system]\nrequires = ["scikit-build-core>=1.0", "packaging>=24.2"]\n')
            with patch.object(build, 'pip') as pip:
                build.modern_torch_wheel(source, source / 'wheels', {})
            self.assertEqual(pip.call_args_list[0].args, ('install', '--prefer-binary', 'scikit-build-core>=1.0', 'packaging>=24.2'))
            self.assertIn('--no-build-isolation', pip.call_args_list[1].args)

    def test_cache_statistics_survive_build_failure(self):
        script = (ROOT / 'scripts/linux.sh').read_text()
        self.assertIn("trap 'ccache --show-stats' EXIT", script)

    def test_linux_timeout_stops_compilers_before_cache_archiving(self):
        script = (ROOT / 'scripts/linux.sh').read_text()
        self.assertIn('timeout --signal=TERM --kill-after=30s 300m python scripts/build.py', script)
        workflow = (ROOT / '.github/workflows/build.yml').read_text()
        self.assertIn('docker run --rm --init --name "$BUILD_CONTAINER"', workflow)
        self.assertIn('docker rm --force "$BUILD_CONTAINER"', workflow)

    @unittest.skipUnless(sys.platform == 'win32', 'Windows free-threaded native ABI probe')
    def test_windows_free_threaded_cmake_links_and_imports_the_target_abi(self):
        import sysconfig
        if not sysconfig.get_config_var('Py_GIL_DISABLED'):
            self.skipTest('requires a free-threaded interpreter')
        (ROOT / '.tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / '.tmp') as directory:
            root = Path(directory)
            (root / 'cmake').mkdir()
            helper = root / 'cmake/TorchAudioHelper.cmake'
            helper.write_text('set (Python3_FIND_ABI "ANY" "ANY" "ANY" "ANY")\n')
            build.patch_audio_free_threaded(root)
            (root / 'CMakeLists.txt').write_text(
                'cmake_minimum_required(VERSION 3.30)\nproject(abi_probe C)\n' +
                helper.read_text() +
                '\nfind_package(Python3 REQUIRED COMPONENTS Development)\n'
                'file(WRITE "${CMAKE_BINARY_DIR}/python-library.txt" "${Python3_LIBRARIES}")\n'
                'add_library(_abi_probe MODULE probe.c)\n'
                'target_link_libraries(_abi_probe PRIVATE Python3::Python)\n'
                'set_target_properties(_abi_probe PROPERTIES PREFIX "" SUFFIX ".pyd")\n')
            (root / 'probe.c').write_text(
                '#include <Python.h>\n'
                '#ifndef Py_GIL_DISABLED\n#error wrong Python object ABI\n#endif\n'
                'static struct PyModuleDef def = {PyModuleDef_HEAD_INIT, "_abi_probe", NULL, -1, NULL};\n'
                'PyMODINIT_FUNC PyInit__abi_probe(void) {\n'
                '  PyObject *m = PyModule_Create(&def);\n'
                '  if (m) PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED);\n'
                '  return m;\n}\n')
            subprocess.check_call([sys.executable, '-m', 'cmake', '-S', str(root), '-B', str(root / 'out'),
                                   '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DPython3_ROOT_DIR=' + sys.base_prefix])
            library = (root / 'out/python-library.txt').read_text().lower()
            self.assertTrue(library.endswith('python313t.lib'), library)
            subprocess.check_call([sys.executable, '-m', 'cmake', '--build', str(root / 'out')])
            subprocess.check_call([sys.executable, '-c', 'import _abi_probe; print("WINDOWS_FREE_THREADED_ABI_IMPORT_OK")'], cwd=root / 'out')


if __name__ == '__main__':
    unittest.main()
