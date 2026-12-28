"""Read only matching local CPython headers. Never change either Python installation."""
from pathlib import Path
import json,os,hashlib,re,sys,shutil,tempfile,sysconfig,subprocess,importlib.util
from transport import fsha as digest, require as need
def cprobe(include,version,compiler_include=None):
    # Compile a loadable extension, including the platform-specific pyconfig.h.
    need(os.environ.get('CPATH')==str(include),'CPATH must be task-local')
    need(tuple(sys.version_info[:3])==tuple(version),'unexpected worker Python')
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);source=d/'probe.c'
        source.write_text("""#include <Python.h>
static PyObject* ident(PyObject* self,PyObject* ignored) {
  return Py_BuildValue("(iiiinn)",PY_MAJOR_VERSION,PY_MINOR_VERSION,PY_MICRO_VERSION,
      (int)sizeof(void*),(Py_ssize_t)sizeof(Py_ssize_t),(Py_ssize_t)sizeof(PyObject));
}
static PyMethodDef methods[]={{"ident",ident,METH_NOARGS,NULL},{NULL,NULL,0,NULL}};
static struct PyModuleDef def={PyModuleDef_HEAD_INIT,"dj_r2_probe",NULL,-1,methods};
PyMODINIT_FUNC PyInit_dj_r2_probe(void){return PyModule_Create(&def);}
""")
        so=d/('dj_r2_probe'+sysconfig.get_config_var('EXT_SUFFIX'))
        cmd=['/usr/bin/gcc',str(source),'-O3','-shared','-fPIC','-Wno-psabi','-o',str(so),'-I'+(compiler_include or sysconfig.get_path('include')),'-MD','-MF',str(d/'used.d')]
        subprocess.run(cmd,check=True,timeout=90)
        used=(d/'used.d').read_text()
        need(str(include/'Python.h') in used and str(include/'pyconfig.h') in used,'compiler did not use controlled headers')
        spec=importlib.util.spec_from_file_location('dj_r2_probe',so)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        import ctypes
        val=mod.ident()
        need(val==tuple(version)+(ctypes.sizeof(ctypes.c_void_p),ctypes.sizeof(ctypes.c_ssize_t),object.__basicsize__),'C extension ABI mismatch')
        return {'compiled':True,'loaded':True,'abi':list(val),'so_sha256':digest(so),'gcc_sha256':digest(Path('/usr/bin/gcc'))}
