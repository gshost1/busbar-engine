#!/bin/bash
# Builds blood/build/layer from the ds package in layer/ and the expert kernel next to it.
#   layer.sh [native|model|fallback|dense-test]
# native needs AVX-512 VNNI, VBMI and BF16. model runs the same wide expert code through portable
# lowerings, fallback runs the scalar expert path; both work on any host. Default: native on a
# host that has the features, else model.
set -euo pipefail
cd "$(dirname "$0")"
wide=$(realpath "${BLOOD_WIDE:-../.local/wide}")
dir=$(realpath -m "${LAYER_BUILD:-../.local/layer-build}")
mode=${1:-}
if [[ -z $mode ]]; then
    mode=model
    if grep -q avx512_vnni /proc/cpuinfo && grep -Eqw "avx512_?vbmi" /proc/cpuinfo && grep -q avx512_bf16 /proc/cpuinfo; then mode=native; fi
fi
export BLOOD_JOBS=${BLOOD_JOBS:-2}
if [[ $(uname -m) == x86_64 ]]; then
    export BLOOD_CC="$PWD/../static-clang" BLOOD_CPU=x86-64-v3
    if [[ $mode == native ]]; then export BLOOD_CPU=znver4 BLOOD_CC="$PWD/native-clang"; fi
fi
mkdir -p "$dir" ../build
# The expert kernel needs the vector operations of patch 0004. They go into a private copy of
# the standard library, so other Blood packages keep their store.
if [[ ! -d $dir/store || ! -f $dir/installed.patch ]] || ! cmp -s ../toolchain/0004-*.patch "$dir/installed.patch"; then
    root=$(mktemp -d "$dir/sysroot.XXXXXX")
    cp -r "$wide/sysroot/." "$root/"
    patch -d "$root" -p1 < ../toolchain/0004-*.patch
    rm -rf "$dir/store"         # one of another patch: the compiler only writes a new one
    (cd "$root" && env -u BLOOD_STD_STORE -u BLOOD_CC -u BLOOD_CPU "$wide/blood" build --std-store "$dir/store")
    cp ../toolchain/0004-*.patch "$dir/installed.patch"
fi
export BLOOD_STD_STORE="$dir/store"
src="$dir/$mode${LAYER_ENTRY:+-$LAYER_ENTRY}-src"
rm -rf "$src"
mkdir -p "$src"
cp layer/*.blood layer/package.lock experts.blood experts_wide.blood experts_fast.blood "$src/"
case ${BLOOD_INDEX_INT8:-0} in
    0) ;;
    1) sed -i 's/const INDEX_INT8: bool = false/const INDEX_INT8: bool = true/' "$src/layer.blood" ;;
    *) echo "BLOOD_INDEX_INT8 must be 0 or 1" >&2; exit 2 ;;
esac
sed 's/^namespace attention;/namespace ds.num;/' kernel.blood >"$src/kernel.blood"
# Only streaming weight loads opt into NTA. Keep quick head and activations temporal.
case ${BLOOD_PREFETCH_NTA:-0} in
    0) ;;
    1) sed -i 's/std.simd.u8x64.load_ahead(/std.simd.u8x64.load_nta(/g' "$src"/{kernel,num,pair_dense,experts_fast,experts_wide}.blood ;;
    *) echo "BLOOD_PREFETCH_NTA must be 0 or 1" >&2; exit 2 ;;
esac
if [[ $(uname -m) == x86_64 ]]; then
    sed -i 's/const X86: bool = false/const X86: bool = true/' "$src/num.blood"
fi
case $mode in
    native)
        sed -i 's/const ZEN: bool = false/const ZEN: bool = true/' "$src/num.blood" ;;
    model|fallback|dense-test)
        sed -i '/^@target_feature/d;s/std.simd.u8x64.perm2(/permute(/g' "$src/experts_wide.blood"
        cp experts_perm.blood.in "$src/experts_perm.blood"
        # No wide intrinsics in the portable package. The constant ZEN
        # removes these paths; the model can also exercise them in software.
        sed 's/^namespace experts;/namespace ds.num;/' experts_perm.blood.in >"$src/perm.blood"
        sed 's/^namespace experts;/namespace ds.quick;/' experts_perm.blood.in >"$src/quick_perm.blood"
        sed 's/^namespace experts;/namespace ds.fq;/' experts_perm.blood.in >"$src/pair_perm.blood"
        sed -i '/^@target_feature/d;s/std.simd.u8x64.perm2(/permute(/g;s/std.simd.f32x16.bfdot(/soft_bfdot(/g' "$src"/{num,pair_dense,kernel,spark,quick}.blood
        if [[ $mode == dense-test ]]; then
            cp ../model/dense_test.blood.in "$src/dense_check.blood"
            sed -i 's/const ZEN: bool = false/const ZEN: bool = true/' "$src/num.blood"
            sed -i 's/ds.run.main/ds.dense_test.main/' "$src/package.blood"
        fi
        want=true
        if [[ $mode == fallback ]]; then want=false; fi
        sed -i "s/let wide = wide_available()/let wide = $want/" "$src/experts.blood" "$src/spark.blood"
        grep -q "let wide = $want" "$src/experts.blood" ;;
    *) echo "usage: layer.sh [native|model|fallback|dense-test]" >&2; exit 2 ;;
esac
(cd "$src" && "$wide/blood" pkg fetch)      # gguf, pinned by hash in package.lock
# Another program of the package, like the drafter's test (spark_test.sh): LAYER_ENTRY is its main, LAYER_OUT the file.
if [[ -n ${LAYER_ENTRY:-} ]]; then
    sed -i "s/entry: \"[^\"]*\"/entry: \"$LAYER_ENTRY\"/" "$src/package.blood"
    (cd "$src" && "$wide/blood" build --release -o "$LAYER_OUT")
    exit
fi
(cd "$src" && "$wide/blood" build --release -o "$dir/layer-$mode")
cp "$dir/layer-$mode" ../build/layer-$mode
if [[ $mode != dense-test ]]; then cp "$dir/layer-$mode" ../build/layer; fi
