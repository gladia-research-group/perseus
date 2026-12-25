# The kernel headers as host C++ (shim.h): inline assembly replaced, launch functions cut. prep.py <kernels folder>, in an empty folder.
import re,shutil,glob,os,sys
K=sys.argv[1]+'/'  # the kernels' folder; copies go to ./k
shutil.rmtree('k',ignore_errors=True); os.mkdir('k')
for f in glob.glob(K+'*.cuh'): shutil.copy(f,'k/')
def sub(f,fn):
    s=open('k/'+f).read(); s=fn(s); open('k/'+f,'w').write(s)
def noasm(s):
    s=re.sub(r'asm\("ld\.global\.nc\.u32 %0, \[%1\];" : "=r"\((.*?)\) : "l"\((.*)\)\);',r'\1 = *(\2);',s)
    s=re.sub(r'asm\("ld\.global\.nc\.v2\.u32 \{%0, %1\}, \[%2\];" : "=r"\((.*?)\), "=r"\((.*?)\) : "l"\((.*)\)\);',r'{ const uint32_t* z_ = \3; \1 = z_[0]; \2 = z_[1]; }',s)
    return s
def arith(s): return '#include "shim.h"\n'+noasm(s)
sub('arith.cuh',arith)
# dependent launches: the two instructions as calls of shim.h
sub('arith.cuh',lambda s: re.sub(r'#if __CUDA_ARCH__ >= 900\n    asm volatile\("griddepcontrol\.wait;[^\n]*\n#endif','    emu_wait();',re.sub(r'#if __CUDA_ARCH__ >= 900\n    asm volatile\("griddepcontrol\.launch_dependents;[^\n]*\n#endif','    emu_trigger();',s)))
def ntt(s):
    s=noasm(s); i=s.index('// the row passes of a chunk of m rows alone'); s=s[:i]+'}}\n'
    s=re.sub(r'template <int L, bool INV>\nbool launch_rows_q.*?\n}\n','',s,flags=re.S)
    s=re.sub(r'template <class\.\.\. P, class\.\.\. A>\nvoid launch_pdl.*?\n}\n','',s,flags=re.S)
    return s.replace('template <int L, bool INV>\nbool launch_cluster(const NttArgs& b, int m, cudaStream_t s);','')
sub('ntt.cuh',ntt)
sub('ntt_pair.cuh',lambda s: s[:s.index('// ---------------------------------------------------------------- launch')]+'}}\n')
sub('ntt_bulk.cuh',lambda s: s[:s.index('// ---------------------------------------------------------------- launch')].replace('#include "bulk.cuh"\n','').replace('__shared__ __align__(16) char rb_smem_[RB_SMEM<TW>];','char* const rb_smem_ = run_smem;')+'}}\n')
sub('ksrun.cuh',lambda s: s[:s.index('// PC_TUNE_DOT_RUN = 1:')].replace('#include "bulk.cuh"\n','').replace('extern __shared__ __align__(16) char run_smem[];','')+'}}\n')
def cut(m): return lambda s: s[:s.index(m)]+'}}\n'
sub('ntt_slab.cuh',lambda s: s.replace('bconv::mma_u8','mma_u8'))
if os.path.exists('k/ks_cols.cuh'): sub('ks_cols.cuh',lambda s: s.replace('bconv::mma_u8','mma_u8'))
sub('conv_cols.cuh',lambda s: re.sub(r'    using bconv::(bperm|mma_u8);\n','',s).replace('__shfl_xor_sync','warp_xor'))
sub('rescale.cuh',lambda s: s[:s.index('// the column pass of m of its rows')]+'}}\n')
sub('coeffrows.cuh',lambda s: s.replace('#include "coeff_fp.cuh"\n',''))
sub('coeffbulk.cuh',cut('// PC_TUNE_COEFF_BULK limbs per block'))
sub('coeffmany.cuh',cut('template <class MM, int L>\nvoid launch_lz'))
sub('coeffrows.cuh',lambda s: re.sub(r'template <class W, class MM>\nint launch\(.*','}}\n',re.sub(r'template <class MM, int L>\nvoid launch_lz.*?\n}\n','',s,flags=re.S),flags=re.S))
def bconv(s):  # the launches cut, the tensor-core body kept
    i=s.index('template <class W, class MM>\nint launch_wide'); j=s.index('}  // namespace bconv\n}  // namespace pc\n#include "bconv_tc.cuh"')
    s=s[:i]+s[j:]; return s[:s.index('template <class W, class MM>\nint launch(')]+'}}\n'
sub('bconv.cuh',bconv)
for f in ('bconv_tc.cuh','bconv_tcl.cuh','bconv_line.cuh','bconv_quick.cuh'): sub(f,lambda s: s.replace('__shfl_xor_sync','warp_xor'))
for f in ('bconv_tc05.cuh','bconv_line.cuh','bconv_quick.cuh'): sub(f,lambda s: s.replace('#include "bconv.cuh"\n',''))
for f in ('mmfast.cuh','pcmmfast.cuh','ccmmfast.cuh'):
    if os.path.exists('k/'+f): sub(f,cut('// the launches'))
for f in ('pcmm.cuh','ccmm.cuh'): sub(f,cut('template <class W>\nint launch('))
# deps.cpp: the key-switch dots (a regenerated `a` as a function of seed, digit and slot; bulk copies as memcpy), element-wise kernels
def asm0(s): return re.sub(r'asm volatile\(.*?\);',';',s,flags=re.S)
sub('arith.cuh',asm0)
def ks(s):
    i=s.index('// whether a dot is launched dependent'); return asm0(s[:i])+'}}\n#include "ksbulk.cuh"\n'
sub('ks.cuh',lambda s: re.sub(r'chacha::(regen4q|regen_block16|regen_slots4)',r'emu::\1',ks(s)))
sub('chacha.cuh',lambda s: s.replace('__shfl_xor_sync','__shfl_sync'))
open('k/bulk.cuh','w').write('#pragma once\n')
sub('ksbulk.cuh',lambda s: re.sub(r'chacha::(regen_block16)',r'emu::\1',cut('template <class MM, int KS, bool EPI, bool REGEN, bool PACKED>\nbool go(')(s).replace('extern __shared__ __align__(16) char smem[];','alignas(16) static char smem[1<<20]; emu_smem=smem;').replace('(uint32_t)__cvta_generic_to_shared(smem)','0u')))
def em(s):  # without the seeded tensor
    i=s.index('constexpr int SEED_JS'); j=s.index('template <class W>\n__global__ void md_epilogue('); return asm0(s[:i]+s[j:s.index('template <class W, class MM>\nint tensor_l(')])+'}}\n'
sub('em.cuh',em)
sub('elem.cuh',cut('inline dim3 ew_grid('))
sub('ntt_fp.cuh',cut('template <int PASS>\nbool launch_fp'))
sub('ntt_rows_t.cuh',cut('// ---------------------------------------------------------------- launch'))
def fphook(s):  # nttfp.cpp: each butterfly of ct_stage_fp (u, v in; a, b out) to PC_FP_HOOK where it is defined
    old='            const uint32_t u = a;\n            a = G < F ? fp_mul(b, t, u, P) : int_mul(b, w[k], u, P);\n            b = 2 * u - a;\n'
    assert s.count(old)==1,'ntt_fp.cuh: ct_stage_fp is not the code nttfp.cpp checks'
    new=old.replace('            a = G','#ifdef PC_FP_HOOK\n            const uint32_t v_ = b;\n#endif\n            a = G')+'#ifdef PC_FP_HOOK\n            PC_FP_HOOK(G < F, u, v_, t, w[k], P, a, b);\n#endif\n'
    return s.replace(old,new)
sub('ntt_fp.cuh',fphook)
for f in glob.glob('k/*.cuh'):
    s=open(f).read(); t=re.sub(r'#include <cuda[^>]*>','',s)
    if t!=s: open(f,'w').write(t)
