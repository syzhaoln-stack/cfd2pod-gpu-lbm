"""Build a specialised CPU or GPU kernel. No GPU is needed for host checks."""
from dataclasses import dataclass,asdict
from functools import lru_cache
import ctypes as ct
import hashlib,os,shutil,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
from .lattice import lattice

HERE=Path(__file__).resolve().parent
@dataclass(frozen=True)
class Options:
    q: int=9
    model: str='rlb'
    dtype: str='f4'
    x: str='periodic'
    y: str='periodic'
    z: str='periodic'
    les: bool=False
    sponge: bool=False
    force: bool=True
    source: bool=True
    regularize_ends: bool=False
    integrate: bool=False
    def __post_init__(self):
        lattice(self.q)
        if (self.model not in ('rlb','bgk','trt','rr3','rr3-bulk') or self.dtype not in ('f4','f8')
            or (self.model=='rr3-bulk' and self.q!=9)
            or self.x not in ('periodic','pressure','characteristic','nee-pressure','nee-characteristic','nee-buffer-characteristic','nee-buffer-convective')
            or self.y not in ('periodic','slip','wall','uniform','open-pressure') or self.z not in ('periodic','wall')
            or (self.y=='open-pressure' and (self.q!=9 or not self.x.startswith('nee-')))
            or (self.y=='uniform' and (not self.x.startswith('nee-') or self.z=='wall'))
            or (self.x.startswith('nee-buffer-') and not self.sponge)
            or (self.q==9 and self.z!='periodic') or (self.x=='periodic' and self.sponge)):
            raise ValueError(f'Inconsistent scheme: {self}')
    @property
    def dtype_np(self):return np.dtype(self.dtype).type

def source(opt):
    s=lattice(opt.q)
    def seq(a):return '{'+','.join(map(str,a))+'}'
    data={'Q':s.q,'D':2 if s.q==9 else 3,'type':'float' if opt.dtype=='f4' else 'double',
          'ROOT':'__builtin_sqrtf' if opt.dtype=='f4' else '__builtin_sqrt',
          'model':0 if opt.model in ('rr3','rr3-bulk') else ('rlb','bgk','trt').index(opt.model),'les':int(opt.les),
          'force':int(opt.force),'source':int(opt.source),'sponge':int(opt.sponge),
          'open':int(opt.x!='periodic'),'ym':1 if opt.y in ('uniform','open-pressure') else ('periodic','slip','wall').index(opt.y),
          'zw':int(opt.z=='wall'),'characteristic':int(opt.x.endswith('characteristic')),
          'SPARG':',strength' if opt.sponge else '','SPPARAM':',real strength' if opt.sponge else '',
          'opp':seq(s.opp),'mirror':seq(s.mirror),'planar':seq(s.planar),
          'weights':seq('S(%.17g)' % v for v in s.w)}
    for a,b in zip(('cx','cy','cz'),s.c.T):data[a]=seq(b)
    src=(HERE/'kernel.in').read_text(encoding='utf-8')
    if opt.x.startswith('nee-'):
        lo=src.index('#if XOPEN\n    if(x==0 || x==nx-1)')
        hi=src.index('    real strength=sp(',lo)
        src=src[:lo]+(HERE/'nee.in').read_text(encoding='utf-8')+'\n'+src[hi:]
    if opt.x=='nee-buffer-convective':
        loc=src.index('        real s0=S(1.5)*(u*u+v*v+w0*w0);')
        src=src[:loc]+(HERE/'advective.in').read_text(encoding='utf8')+'\n'+src[loc:]
    if opt.y=='uniform':
        loc=src.index('    real strength=sp(')
        src=src[:loc]+(HERE/'farfield.in').read_text(encoding='utf8')+'\n'+src[loc:]
    if opt.y=='open-pressure':
        loc=src.index('    real strength=sp(')
        src=src[:loc]+(HERE/'pressure_side.in').read_text(encoding='utf8')+'\n'+src[loc:]
    if opt.x.startswith('nee-buffer-'):
        # Taper the relaxation over the first fifth of the outlet-buffer length.
        # Strength 1/4 reaches tau ~0.713 at x=0 if tau_bulk ~0.5.
        target='      if(nx-1-x < width) {'.strip()
        if src.count(target)!=1:raise RuntimeError('Missing entrance modifier')
        src=src.replace(target,'''if(S(5)*x<width){
        real t=1-S(5)*x/width; return S(0.25)*t*t*(3-2*t);
    }
    '''+target)
    for name,value in data.items():src=src.replace('@'+name+'@',str(value))
    if opt.model in ('rr3','rr3-bulk'):
        pre,post=(HERE/'rr3.in').read_text(encoding='utf8').split('/* OUTPUT */')
        at='    real u1=u+du;'
        store='        b[(wide)l*n+i]=geq+(w[l]*S(4.5))*keep*stress;'
        if src.count(at)!=1 or src.count(store)!=1:raise RuntimeError('RR3 template mismatch')
        if opt.model=='rr3-bulk':
            # D2Q9 experiment: set the trace relaxation rate to one. The
            # deviatoric part and shear retain the local tau. Do this before
            # both H2 and H3 reconstruction and after the usual LES sensor.
            pre='    real trace_half=HALF*(a+e); a-=trace_half; e-=trace_half;\n'+pre
        src=src.replace(at,at+'\n'+pre).replace(store,post)
    if opt.regularize_ends and opt.x!='periodic' and opt.model not in ('rlb','rr3','rr3-bulk'):
        # Post-reconstruction H2 projection on both open boundary planes only.
        a=src.index("INLINE void collide(")
        b=src.index("INLINE real sp(")
        regular=src[a:b].replace("void collide(","void end_projection(").replace("MODEL","0")
        src=src[:b]+regular+src[b:]
        j=src.rindex("    collide(g,b,i,n,tau,cs,magic,du")
        k=src.index(";",j)+1
        src=src[:j]+"    if(x==0 || x==nx-1)"+src[j:k].replace("collide(","end_projection(")+" else "+src[j:]
    if opt.integrate:
        src=src.replace("Q+l]=out+g[l];","Q+l]+=out+g[l];")
    assert '@' not in src
    return src

def findcc():
    env=os.environ
    choices=[env.get("WINDLAB_CC"),shutil.which("clang"),shutil.which("gcc"),shutil.which("zig")]
    root=Path(env.get('WINDLAB_CACHE',HERE.parents[2]/'.runtime/boxlbm_toolchain'))
    choices.extend(root/p for p in ['chunked/ziglang/zig.exe','compiler/ziglang/zig.exe','zigpy/ziglang/zig.exe'])
    # The optional PyPI ziglang wheel can be installed in an isolated environment.
    import importlib.util
    wheel=importlib.util.find_spec('ziglang')
    if wheel and wheel.submodule_search_locations:
        choices.extend(Path(d)/('zig.exe' if os.name=='nt' else 'zig') for d in wheel.submodule_search_locations)
    choices.extend([env.get('WINDLAB_TCC'),root/'tcc/tcc.exe'])
    for v in choices:
        if v and Path(v).is_file():return Path(v).resolve()
    raise FileNotFoundError("Set WINDLAB_CC to Clang, GCC, Zig or TinyCC. CUDA uses CuPy instead.")

@lru_cache(maxsize=64)
def cpu(opt,guard=False,transfer=False):
    text=guard_source(opt) if guard else source(opt)
    if transfer:
        text=transfer_source(opt)
        if transfer=='templates':
            from .compact import template_kernel
            text=template_kernel(text)
    return cpu_from_source(opt,text,guard=guard,transfer=transfer)

def cpu_from_source(opt,text,*,guard=False,transfer=False):
    """Compile an internally generated kernel. Cache key includes all source bytes."""
    compiler=findcc()
    cc=compiler.stem.lower()
    cache=Path(os.environ.get("WINDLAB_BUILD",Path(tempfile.gettempdir())/'windlab_build'))
    cache.mkdir(exist_ok=True,parents=True)
    suffix='.dll' if os.name=='nt' else ('.dylib' if sys.platform=='darwin' else '.so')
    flags=['-shared']
    if cc=='tcc':flags+=['-O2']
    else:
        if cc=='zig':flags.insert(0,'cc')
        flags+=['-std=c99','-O3','-fno-math-errno','-ffp-contract=off']
        if cc=='zig':flags+=['-fno-stack-protector','-fno-sanitize=all','-fno-stack-check']
        else:flags+=['-march=native']
        if os.name!='nt':flags+=['-fPIC']
        if cc=='zig' and os.name=='nt':
            flags+=['-nostdlib','-Wl,--entry,WindEntry']
            text+="\nunsigned int _tls_index=0;\nint WindEntry(void* a,unsigned int b,void* c){return 1;}\n"
    key=hashlib.sha256((str(compiler)+str(flags)+text).encode()).hexdigest()[:20]
    dll=cache/('wl_'+key+suffix)
    if not dll.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            src=Path(tmp)/'wind.c'
            src.write_text(text,encoding='utf8')
            dest=Path(tmp)/dll.name
            p=subprocess.run([str(compiler),*flags,str(src),'-o',str(dest)],capture_output=True,text=True,errors='replace')
            if p.returncode:
                raise RuntimeError(f"{cc} build failed. {p.stderr[:2000]}")
            if not dll.exists():
                try:os.replace(dest,dll)
                except FileExistsError:pass
    fn=ct.CDLL(str(dll)).advance
    fp=ct.c_float if opt.dtype=='f4' else ct.c_double
    ip,p=ct.c_int,ct.c_void_p
    fn.restype=None
    fn.argtypes=[p,p,p,p,p,ip,ip,ip,ip,fp,fp,fp,fp,ip,p,ip,p,ip,ip,ip]
    if transfer:
        fn=ct.CDLL(str(dll)).wl_transfer
        fn.argtypes=[p,p,p,p,p,p,ip,ip,ip,ip,fp,fp]
        fn.restype=None
        return fn
    if guard:
        filt=ct.CDLL(str(dll)).filter_j
        filt.argtypes=[p,p,p,ip,ip,ip,fp]
        filt.restype=None
        return filt
    return fn

def transfer_source(opt):
    """Transfer post-collision populations; reconstruct RR3 from transferred conserved moments and stress."""
    if opt.model=='rr3-bulk':raise ValueError('Separate bulk relaxation is tested only on a uniform grid')
    src=source(opt)
    trans=(HERE/'transfer.in').read_text(encoding='utf8')
    if opt.model=='rr3':
        if opt.les or opt.sponge or opt.x!='periodic':raise ValueError('Transfer uses a separate collision template')
        start=src.index("INLINE void collide(")
        # Reuse the same second- and third-order projections as the main kernel.
        # The inter-level stress ratio can exceed one; it is not a relaxation rate.
        helper=src[start:src.index("INLINE real sp(",start)]
        helper=helper.replace("void collide(","void reconstruct_rr3(").replace("real tau0,","real ratio,")
        helper=helper.replace("real tau=tau0;","").replace("real keep=1-1/tau;","real keep=ratio;")
        assert 'tau0' not in helper and 'keep=ratio' in helper
        a=trans.index('    real rho=1+d')
        b=trans.index('\n}',a)
        trans=helper+'\n'+trans[:a]+'    reconstruct_rr3(pop,target,destination[row],to_n,factor,0,0,0);'+trans[b:]
    return src+'\n'+trans

def guard_source(opt):
    return source(opt)+'\n'+(HERE/'guard.in').read_text(encoding='utf8')

@lru_cache(maxsize=12)
def gpu_filter(opt,device):
    import cupy as cp
    with cp.cuda.Device(device):
        mod=cp.RawModule(code=guard_source(opt),options=('--std=c++14','--fmad=false'),backend='nvrtc')
        return mod.get_function('gather_j'),mod.get_function('filter_j')

@lru_cache(maxsize=32)
def gpu(opt,device=0,split=False):
    import cupy as cp
    with cp.cuda.Device(device):
        flags=('--std=c++14','--fmad=false')
        if split:
            mod=cp.RawModule(code=split_source(opt),options=flags,backend='nvrtc')
            return mod.get_function('regular_grid'),mod.get_function('rim_grid')
        return cp.RawKernel(source(opt),'advance',options=flags,backend='nvrtc')

def split_source(opt):
    return source(opt)+'\n'+(HERE/'split.in').read_text(encoding='utf-8')
