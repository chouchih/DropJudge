"""Read only matching local CPython headers. Never change either Python installation."""
from pathlib import Path
import json,os,hashlib,re,sys,shutil,tempfile,sysconfig,subprocess,importlib.util
from verify_output import digest,need
def inspect(prefix,exe,version):
    ver='.'.join(map(str,version[:2]))
    binary=prefix/'bin'/('python'+ver)
    inc=prefix/'include'/('python'+ver)
    need(binary.is_file() and digest(binary)==digest(exe),'interpreter bytes differ or absent: '+str(binary))
    for file in ['Python.h','pyconfig.h','patchlevel.h','cpython/object.h']:
        need((inc/file).is_file(),'required header absent: '+str(inc/file))
    text=(inc/'patchlevel.h').read_text()
    for macro,v in zip(('MAJOR','MINOR','MICRO'),version):
        found=re.search(r'^\s*#\s*define\s+PY_'+macro+r'_VERSION\s+(\d+)\b',text,re.M)
        need(found and int(found[1])==v,'CPython '+macro+' mismatch')
    return inc

def manifest(inc):
    items={}
    for p in sorted(inc.rglob('*.h')):
        need(p.is_file() and p.resolve().is_relative_to(inc.resolve()),'unsafe header path '+str(p))
        items[p.relative_to(inc).as_posix()]=digest(p)
    return items

def stage(prefix,exe,target,version=(3,12,3)):
    src=inspect(prefix,exe,version)
    data=manifest(src)
    if not os.path.lexists(target):
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            tmp=Path(tmp);tree=tmp/'headers';tree.mkdir()
            for n,h in data.items():
                to=tree/n;to.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(src/n,to);to.chmod(0o444)
            need(data==manifest(tree),'staged header bytes differ')
            for p in tree.rglob('*'):
                if p.is_dir():p.chmod(0o555)
            tree.rename(target);target.chmod(0o555)
    need(target.resolve()==target and data==manifest(target),'header tree mismatch')
    for p in [target,*target.rglob('*')]:
        need(not p.is_symlink() and p.stat().st_uid==os.geteuid() and not p.stat().st_mode&0o022 and
             (p.is_dir() or p.suffix=='.h'),'unsafe header tree')
    return dict(version=list(version),count=len(data),source=str(src),exe_sha256=digest(exe),
                headers_sha256=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest())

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
