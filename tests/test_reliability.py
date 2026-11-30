import os
from pathlib import Path
import sys
import tempfile
import subprocess
import re
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build
import plan
from github_api import bundle_complete


class ReliabilityTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == 'win32', 'native Windows CMake try_run probe')
    def test_native_windows_cached_cmake_try_run_links_and_runs(self):
        (ROOT / '.tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / '.tmp') as directory:
            work = Path(directory)
            env = os.environ.copy()
            env.update(build.compiler_cache_environment())
            env.update(build.windows_compiler_environment({'cuda': '13.2.0'}))
            env['CCACHE_DIR'] = str(work / 'cache')
            env['CCACHE_LOGFILE'] = str(work / 'ccache.log')
            cuda = bool(os.environ.get('LEGACY_TEST_CUDA13'))
            (work / 'probe.cc').write_text('#include <cstdio>\n' + ('#include <cuda.h>\n' if cuda else '') + 'int main() { printf("probe-ok"); return 0; }\n')
            (work / 'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.30)
cmake_policy(SET CMP0141 NEW)
set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT Embedded)
project(probe LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
string(APPEND CMAKE_CXX_FLAGS " /bigobj /FS")
''' + ('''find_package(CUDAToolkit REQUIRED)
set(extra CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${CUDAToolkit_INCLUDE_DIRS}" LINK_LIBRARIES CUDA::cudart_static)
''' if cuda else 'set(extra)\n') + '''try_run(result compiled "${PROJECT_BINARY_DIR}" "${PROJECT_SOURCE_DIR}/probe.cc"
  ${extra} RUN_OUTPUT_VARIABLE output COMPILE_OUTPUT_VARIABLE log)
if(NOT compiled OR NOT result EQUAL 0 OR NOT output STREQUAL "probe-ok")
  message(FATAL_ERROR "try_run failed: ${compiled} / ${result} / ${output} / ${log}")
endif()
''')
            try:
                subprocess.check_call(['cmake', '-S', str(work), '-B', str(work / 'build'), '-G', 'Ninja'], env=env)
            finally:
                if (work / 'ccache.log').exists():
                    print((work / 'ccache.log').read_text(errors='replace'), flush=True)

    @unittest.skipUnless(sys.platform == 'win32', 'native Windows compiler probe')
    def test_native_windows_compiler_cache_reuses_object(self):
        (ROOT / '.tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / '.tmp') as directory:
            work = Path(directory)
            env = os.environ.copy()
            env['CCACHE_DIR'] = str(work / 'cache')
            env['CCACHE_COMPILERCHECK'] = 'content'
            if os.environ.get('LEGACY_TEST_CUDA13'):
                source = work / 'probe.cu'
                source.write_text('#include <cuda/std/type_traits>\n__global__ void probe() {}\n')
                env.update(build.windows_compiler_environment({'cuda': '13.2.0'}))
                command = ['ccache', 'nvcc', '-std=c++20', '-arch=sm_75', '-c', str(source), '-o', str(work / 'probe.obj')]
            else:
                source = work / 'probe.cpp'
                source.write_text('int probe() { return 42; }\n')
                command = ['ccache', 'cl', '/nologo', '/c', str(source), '/Fo' + str(work / 'probe.obj')]
            subprocess.check_call(command, env=env)
            (work / 'probe.obj').unlink()
            subprocess.check_call(command, env=env)
            self.assertGreater((work / 'probe.obj').stat().st_size, 0)
            stats = subprocess.check_output(['ccache', '--show-stats'], env=env, text=True)
            print(stats, flush=True)
            self.assertGreaterEqual(int(re.search(r'Hits:\s+(\d+)', stats).group(1)), 1)

    @unittest.skipUnless(sys.platform == 'win32', 'native Windows process tree probe')
    def test_native_windows_deadline_stops_child(self):
        import windows_deadline
        self.assertEqual(windows_deadline.execute([sys.executable, '-c', 'import time; time.sleep(120)'], 0.5), 124)

    def test_windows_uses_the_same_compiler_cache_launchers(self):
        with patch.object(build.shutil, 'which', return_value='ccache.exe'):
            env = build.compiler_cache_environment()
        for language in ('C', 'CXX', 'CUDA'):
            self.assertEqual(env['CMAKE_' + language + '_COMPILER_LAUNCHER'], 'ccache')

    def test_windows_deadline_kills_tree_before_returning_for_cache_save(self):
        import windows_deadline
        with patch.object(windows_deadline.subprocess, 'Popen') as popen, patch.object(windows_deadline.subprocess, 'run') as run:
            popen.return_value.pid = 123
            popen.return_value.wait.side_effect = [subprocess.TimeoutExpired('build', 1), 1]
            run.return_value.returncode = 0
            self.assertEqual(windows_deadline.execute(['build'], 1), 124)
            run.assert_called_once_with(['taskkill', '/PID', '123', '/T', '/F'], check=False)

    def test_windows_compiler_cache_is_saved_before_job_timeout(self):
        workflow = (ROOT / '.github/workflows/build.yml').read_text()
        self.assertIn('python scripts/windows_deadline.py', workflow)
        self.assertIn('Install Windows compiler cache', workflow)
        self.assertIn('Save Windows compiler cache', workflow)

    def test_only_uploaded_nonempty_three_wheel_bundles_are_complete(self):
        spec = {'id': 'bundle', 'local': 'cu132.test.cp311'}
        assets = [{'name': 'bundle.json', 'state': 'uploaded', 'size': 500}]
        assets += [{'name': p + '-2.15.0+cu132.test.cp311-py3-none-any.whl', 'state': 'uploaded', 'size': 100}
                   for p in ('torch', 'torchvision', 'torchaudio')]
        self.assertTrue(bundle_complete(spec, assets))
        for state in ('starter', 'open'):
            incomplete = [dict(a) for a in assets]
            incomplete[0]['state'] = state
            self.assertFalse(bundle_complete(spec, incomplete))
        self.assertFalse(bundle_complete(spec, assets[:-1]))
        incomplete = [dict(a) for a in assets]
        incomplete[-1]['size'] = 0
        self.assertFalse(bundle_complete(spec, incomplete))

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
        with patch.object(build.sys, 'platform', 'win32'), patch.dict(os.environ, {'CXXFLAGS': '/existing'}, clear=True):
            env = build.windows_compiler_environment({'cuda': '13.2.0'})
        self.assertNotIn('CL', env)
        self.assertIn('/Zc:preprocessor', env['CFLAGS'])
        self.assertIn('/Zc:preprocessor', env['CXXFLAGS'])
        self.assertIn('/existing', env['CXXFLAGS'])
        self.assertIn('-Xcompiler=/Zc:preprocessor', env['NVCC_APPEND_FLAGS'])

    def test_cached_windows_build_does_not_silently_drop_implicit_flags(self):
        with patch.object(build.sys, 'platform', 'win32'), patch.dict(os.environ, {'CL': '/custom'}):
            with self.assertRaisesRegex(RuntimeError, 'CL/_CL_'):
                build.windows_compiler_environment({'cuda': '13.2.0'})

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

    def test_cuda_installers_do_not_compete_with_compiler_cache_storage(self):
        for name in ('build.yml', 'check.yml'):
            workflow = (ROOT / '.github/workflows' / name).read_text()
            installer = workflow.split('uses: Jimver/cuda-toolkit@', 1)[1].split('\n      -', 1)[0]
            self.assertIn("use-github-cache: 'false'", installer)

    @unittest.skipUnless(sys.platform == 'win32' and os.environ.get('LEGACY_TEST_CUDA13') == '1',
                         'opt-in native Windows/CUDA 13 compiler probe')
    def test_windows_cuda13_really_compiles_cccl_with_the_host_preprocessor(self):
        cuda = Path(os.environ['CUDA_PATH'])
        (ROOT / '.tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / '.tmp') as directory:
            root = Path(directory)
            source = root / 'probe.cu'
            source.write_text('#include <cuda/std/type_traits>\n'
                              'static_assert(cuda::std::is_integral<int>::value);\n'
                              '__global__ void probe(int *p) { *p = 1; }\n')
            env = os.environ.copy()
            env.update(build.windows_compiler_environment({'cuda': '13.2.0'}))
            subprocess.check_call([str(cuda / 'bin/nvcc.exe'), '-std=c++20', '-arch=sm_75',
                                   '-I' + str(cuda / 'include/cccl'), '-c', str(source),
                                   '-o', str(root / 'probe.obj')], env=env)
            self.assertGreater((root / 'probe.obj').stat().st_size, 0)
            print('WINDOWS_CUDA13_CCCL_COMPILE_OK', flush=True)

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
