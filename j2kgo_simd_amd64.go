// Copyright 2026-2027 肖其顿 (XIAO QI DUN)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//go:build amd64 && !purego

package j2kgo

// simdHasAVX2 记录当前CPU与操作系统是否共同支持AVX2指令集
var simdHasAVX2 = hasAVX2Asm()

// hasAVX2Asm 通过CPUID与XGETBV零依赖探测OS与CPU对AVX2的完整支持
// 返回: bool 是否支持AVX2
func hasAVX2Asm() bool

// lift53InvPredictI32AVX2 使用AVX2处理8对齐长度的5/3逆变换偶位预测行
//
//go:noescape
func lift53InvPredictI32AVX2(dst, a, b *int32, n int)

// lift53InvUpdateI32AVX2 使用AVX2处理8对齐长度的5/3逆变换奇位更新行
//
//go:noescape
func lift53InvUpdateI32AVX2(dst, a, b *int32, n int)

// lift53FwdUpdateI32AVX2 使用AVX2处理8对齐长度的5/3正变换偶位更新行
//
//go:noescape
func lift53FwdUpdateI32AVX2(dst, a, b *int32, n int)

// lift53InvPredictOutI32AVX2 使用AVX2处理8对齐长度的5/3逆变换偶位预测异地输出行
//
//go:noescape
func lift53InvPredictOutI32AVX2(dst, src, a, b *int32, n int)

// lift53InvUpdateOutI32AVX2 使用AVX2处理8对齐长度的5/3逆变换奇位更新异地输出行
//
//go:noescape
func lift53InvUpdateOutI32AVX2(dst, src, a, b *int32, n int)

// lift53FwdPredictOutI32AVX2 使用AVX2处理8对齐长度的5/3正变换奇位预测异地输出行
//
//go:noescape
func lift53FwdPredictOutI32AVX2(dst, src, a, b *int32, n int)

// lift53FwdUpdateOutI32AVX2 使用AVX2处理8对齐长度的5/3正变换偶位更新异地输出行
//
//go:noescape
func lift53FwdUpdateOutI32AVX2(dst, src, a, b *int32, n int)

// lift53InvUpdateInterleaveI32AVX2 使用AVX2处理8对齐长度的5/3水平逆变换更新并交错写回
//
//go:noescape
func lift53InvUpdateInterleaveI32AVX2(dst, hi, loA, loB *int32, n, hiFirst int)

// deinterleaveI32AVX2 使用AVX2处理8对齐对数的int32交错行拆分
//
//go:noescape
func deinterleaveI32AVX2(evenDst, oddDst, src *int32, n int)

// scaleCopyF32AVX2 使用AVX2处理8对齐长度的float32行缩放复制
//
//go:noescape
func scaleCopyF32AVX2(dst, src *float32, n int, factor float32)

// lift97F32AVX2 使用AVX2处理8对齐长度的float32 9/7垂直提升行
//
//go:noescape
func lift97F32AVX2(dst, a, b *float32, n int, factor float32)

// lift97OutF32AVX2 使用AVX2处理8对齐长度的float32 9/7异地输出提升行
//
//go:noescape
func lift97OutF32AVX2(dst, src, a, b *float32, n int, factor float32)

// lift97InterleaveF32AVX2 使用AVX2处理8对齐对数的float32 9/7末步提升并交错写回
//
//go:noescape
func lift97InterleaveF32AVX2(dst, hi, loA, loB *float32, n, hiFirst int, factor float32)

// deinterleaveScaleF32AVX2 使用AVX2处理8对齐对数的float32解交错缩放行
//
//go:noescape
func deinterleaveScaleF32AVX2(evenDst, oddDst, src *float32, n int, evenScale, oddScale float32)

// scaleCopyF64AVX2 使用AVX2处理4对齐长度的float64行缩放复制
//
//go:noescape
func scaleCopyF64AVX2(dst, src *float64, n int, factor float64)

// lift97F64AVX2 使用AVX2处理4对齐长度的float64 9/7垂直提升行
//
//go:noescape
func lift97F64AVX2(dst, a, b *float64, n int, factor float64)

// lift97OutF64AVX2 使用AVX2处理4对齐长度的float64 9/7异地输出提升行
//
//go:noescape
func lift97OutF64AVX2(dst, src, a, b *float64, n int, factor float64)

// lift97InterleaveF64AVX2 使用AVX2处理4对齐对数的float64 9/7末步提升并交错写回
//
//go:noescape
func lift97InterleaveF64AVX2(dst, hi, loA, loB *float64, n, hiFirst int, factor float64)

// deinterleaveScaleF64AVX2 使用AVX2处理4对齐对数的float64解交错缩放行
//
//go:noescape
func deinterleaveScaleF64AVX2(evenDst, oddDst, src *float64, n int, evenScale, oddScale float64)

// deinterleaveRGBA8AVX2 使用AVX2处理16对齐像素数的8位RGBA单趟解交错
//
//go:noescape
func deinterleaveRGBA8AVX2(rDst, gDst, bDst, aDst, src *byte, n int)

// deinterleaveRGBA8SSE2 使用SSE2处理16对齐像素数的8位RGBA单趟解交错
//
//go:noescape
func deinterleaveRGBA8SSE2(rDst, gDst, bDst, aDst, src *byte, n int)

// deinterleaveF64AVX2 使用AVX2处理4对齐对数的float64交错行拆分
//
//go:noescape
func deinterleaveF64AVX2(evenDst, oddDst, src *float64, n int)

// rctInverseI32AVX2 使用AVX2处理8对齐长度的int32 RCT逆变换
//
//go:noescape
func rctInverseI32AVX2(y, cb, cr *int32, n int)

// rctForwardI32AVX2 使用AVX2处理8对齐长度的int32 RCT正变换
//
//go:noescape
func rctForwardI32AVX2(rp, gp, bp *int32, n int)

// storeComponentI32ToU8AVX2 使用AVX2处理8对齐长度的int32样本裁剪偏移写8位字节行
//
//go:noescape
func storeComponentI32ToU8AVX2(dst *byte, src *int32, n int, lo, hi, off int32)

// storeComponentI32ToU16AVX2 使用AVX2处理8对齐长度的int32样本裁剪偏移写16位小端字节行
//
//go:noescape
func storeComponentI32ToU16AVX2(dst *byte, src *int32, n int, lo, hi, off int32)

// storeComponentF32ToU8AVX2 使用AVX2处理8对齐长度的float32样本裁剪舍入写8位字节行
//
//go:noescape
func storeComponentF32ToU8AVX2(dst *byte, src *float32, n int, fLo, fHi, fOff, fBias float32, bias32 int32)

// storeComponentF32ToU16AVX2 使用AVX2处理8对齐长度的float32样本裁剪舍入写16位小端字节行
//
//go:noescape
func storeComponentF32ToU16AVX2(dst *byte, src *float32, n int, fLo, fHi, fOff, fBias float32, bias32 int32)

// ictInverseF32AVX2 使用AVX2处理8对齐长度的float32 ICT逆变换
//
//go:noescape
func ictInverseF32AVX2(y, cb, cr *float32, n int)

// sycc444ToRGBAOpaqueAVX2 使用AVX2处理8对齐长度的8位4:4:4不透明sYCC行转换
//
//go:noescape
func sycc444ToRGBAOpaqueAVX2(dst, y, cb, cr *byte, n int)

// sycc420ToRGBAOpaqueAVX2 使用AVX2处理8对齐长度的8位4:2:0不透明sYCC行转换
//
//go:noescape
func sycc420ToRGBAOpaqueAVX2(dst, y, cb, cr *byte, n int)

// sycc444ToRGBAAVX2 使用AVX2处理8对齐长度的8位4:4:4带Alpha sYCC行转换
//
//go:noescape
func sycc444ToRGBAAVX2(dst, y, cb, cr, alpha *byte, n int)

// sycc420ToRGBAAVX2 使用AVX2处理8对齐长度的8位4:2:0带Alpha sYCC行转换
//
//go:noescape
func sycc420ToRGBAAVX2(dst, y, cb, cr, alpha *byte, n int)

// syccRGBAInPlaceAVX2 使用AVX2原地处理8对齐像素数的RGBA行sYCC到sRGB转换
//
//go:noescape
func syccRGBAInPlaceAVX2(pix *byte, n int)

// packRGBI32ToRGBAOpaqueAVX2 使用AVX2处理8对齐长度的int32 RGB到不透明RGBA打包
//
//go:noescape
func packRGBI32ToRGBAOpaqueAVX2(dst *byte, rp, gp, bp *int32, n int)

// packRGBF32ToRGBAOpaqueAVX2 使用AVX2处理8对齐长度的float32 RGB到不透明RGBA打包
//
//go:noescape
func packRGBF32ToRGBAOpaqueAVX2(dst *byte, rp, gp, bp *float32, n int)

// packRGBAI32ToRGBAAVX2 使用AVX2处理8对齐长度的int32 RGBA打包
//
//go:noescape
func packRGBAI32ToRGBAAVX2(dst *byte, rp, gp, bp, ap *int32, n int)

// packRGBAF32ToRGBAAVX2 使用AVX2处理8对齐长度的float32 RGBA打包
//
//go:noescape
func packRGBAF32ToRGBAAVX2(dst *byte, rp, gp, bp, ap *float32, n int)

// rctPackI32ToRGBAOpaqueAVX2 使用AVX2单趟融合执行8对齐长度的int32 RCT逆变换与不透明RGBA8打包
//
//go:noescape
func rctPackI32ToRGBAOpaqueAVX2(dst *byte, y, cb, cr *int32, n int)

// rctPackI32ToRGBAAVX2 使用AVX2单趟融合执行8对齐长度的int32 RCT逆变换与带Alpha的RGBA8打包
//
//go:noescape
func rctPackI32ToRGBAAVX2(dst *byte, y, cb, cr, a *int32, n int)

// ictPackF32ToRGBAOpaqueAVX2 使用AVX2单趟融合执行8对齐长度的float32 ICT逆变换与不透明RGBA8打包
//
//go:noescape
func ictPackF32ToRGBAOpaqueAVX2(dst *byte, y, cb, cr *float32, n int)

// ictPackF32ToRGBAAVX2 使用AVX2单趟融合执行8对齐长度的float32 ICT逆变换与带Alpha的RGBA8打包
//
//go:noescape
func ictPackF32ToRGBAAVX2(dst *byte, y, cb, cr, a *float32, n int)

// rctStoreU8AVX2 使用AVX2单趟融合执行8对齐长度的int32 RCT逆变换并写出三个8位分量行
//
//go:noescape
func rctStoreU8AVX2(dst0, dst1, dst2 *byte, y, cb, cr *int32, n int, lo, hi, off int32)

// ictStoreU8AVX2 使用AVX2单趟融合执行8对齐长度的float32 ICT逆变换并写出三个8位分量行
//
//go:noescape
func ictStoreU8AVX2(dst0, dst1, dst2 *byte, y, cb, cr *float32, n int, fLo, fHi, fOff, fBias float32, bias32 int32)

// packRGBU8ToRGBAOpaqueAVX2 使用AVX2处理16对齐长度的8位RGB字节到不透明RGBA打包
//
//go:noescape
func packRGBU8ToRGBAOpaqueAVX2(dst, rp, gp, bp *byte, n int)

// packRGBAU8ToRGBAAVX2 使用AVX2处理16对齐长度的8位RGBA字节打包
//
//go:noescape
func packRGBAU8ToRGBAAVX2(dst, rp, gp, bp, ap *byte, n int)

// ictInverseF64AVX2 使用AVX2处理4对齐长度的float64 ICT逆变换
//
//go:noescape
func ictInverseF64AVX2(y, cb, cr *float64, n int)

// ictForwardF64AVX2 使用AVX2处理4对齐长度的float64 ICT正变换
//
//go:noescape
func ictForwardF64AVX2(rp, gp, bp *float64, n int)

// rctInverseI64AVX2 使用AVX2处理4对齐长度的int64 RCT逆变换并校验算术范围
//
//go:noescape
func rctInverseI64AVX2(y, cb, cr *int64, n int) bool

// rctForwardI64AVX2 使用AVX2处理4对齐长度的int64 RCT正变换并校验算术范围
//
//go:noescape
func rctForwardI64AVX2(rp, gp, bp *int64, n int) bool

// dequantStripeF32U32ColAVX2 使用AVX2处理4列对齐条带列优先32位幅度反量化并转置写入4行float32
//
//go:noescape
func dequantStripeF32U32ColAVX2(cols, mag32 *uint32, dst0, dst1, dst2, dst3 *float32, n int, commonHalf, scale float64)

// storeStripeI32U32ColAVX2 使用AVX2处理4列对齐条带列优先32位无损幅度并转置写入4行int32
//
//go:noescape
func storeStripeI32U32ColAVX2(cols, mag32 *uint32, dst0, dst1, dst2, dst3 *int32, n int, midBit uint32)

// dequantStripeF64U32ColAVX2 使用AVX2处理2列对齐条带列优先32位幅度反量化并转置写入4行float64
//
//go:noescape
func dequantStripeF64U32ColAVX2(cols, mag32 *uint32, dst0, dst1, dst2, dst3 *float64, n int, commonHalf, scale float64)

// dequantStripeF32U32ColSPPAVX2 使用AVX2按colVisMask双中点选择反量化SPP截断条带并转置写入4行float32
//
//go:noescape
func dequantStripeF32U32ColSPPAVX2(cols, mag32 *uint32, dst0, dst1, dst2, dst3 *float32, n int, visHalf, unvisHalf, scale float64)

// storeStripeI32U32ColSPPAVX2 使用AVX2按colVisMask双中点选择将SPP截断条带无损幅度转置写入4行int32
//
//go:noescape
func storeStripeI32U32ColSPPAVX2(cols, mag32 *uint32, dst0, dst1, dst2, dst3 *int32, n int, visMid, unvisMid uint32)

// dequantStripeF64U32ColSPPAVX2 使用AVX2按colVisMask双中点选择反量化SPP截断条带并转置写入4行float64
//
//go:noescape
func dequantStripeF64U32ColSPPAVX2(cols, mag32 *uint32, dst0, dst1, dst2, dst3 *float64, n int, visHalf, unvisHalf, scale float64)

// lift53HorizInterleaved4RowsI32AVX2 使用AVX2对4行交错int32样本执行4对对齐的水平5/3融合逆变换
//
//go:noescape
func lift53HorizInterleaved4RowsI32AVX2(src *int32, strideBytes int, state *int32, count int)

// lift53HorizSplit4RowsI32AVX2 使用AVX2对4行分区int32样本执行4对对齐的水平5/3融合逆变换
//
//go:noescape
func lift53HorizSplit4RowsI32AVX2(dst, hi, lo *int32, strideBytes, loStrideBytes int, state *int32, count int)

// lift53HorizForward4RowsI32AVX2 使用AVX2对4行交错int32样本执行4对对齐的水平5/3融合正变换并分区输出
//
//go:noescape
func lift53HorizForward4RowsI32AVX2(dstLo, dstHi, src *int32, srcStrideBytes, outStrideBytes int, state *int32, count int)

// lift53HorizFused1RowI32AVX2 使用AVX2单趟8对对齐融合执行单行分区int32水平5/3逆变换
//
//go:noescape
func lift53HorizFused1RowI32AVX2(dst, hi, lo *int32, ePrev int32, count int) int32

// lift97HorizInverse1RowF64AVX2 使用AVX2单趟4对对齐融合执行单行分区float64水平9/7逆变换
//
//go:noescape
func lift97HorizInverse1RowF64AVX2(dst, hi, lo, state *float64, count int)

// lift97HorizForward1RowF64AVX2 使用AVX2单趟4对对齐融合执行单行交错float64水平9/7正变换并缩放分区输出
//
//go:noescape
func lift97HorizForward1RowF64AVX2(dstLo, dstHi, src, state *float64, count int)

// lift97HorizInverse1RowF32AVX2 使用AVX2单趟8对对齐融合执行单行分区float32水平9/7逆变换
//
//go:noescape
func lift97HorizInverse1RowF32AVX2(dst, hi, lo, state *float32, count int)

// lift97ColInvStepF64AVX2 使用AVX2执行4列对齐的float64 9/7垂直逆变换单步融合提升
//
//go:noescape
func lift97ColInvStepF64AVX2(outEven, outOdd, loSrc, hiSrc, state *float64, cols int)

// lift97ColFwdStepF64AVX2 使用AVX2执行4列对齐的float64 9/7垂直正变换单步融合提升与缩放
//
//go:noescape
func lift97ColFwdStepF64AVX2(outLo, outHi, oSrc, eSrc, state *float64, cols int)

// lift97ColInvStepF32AVX2 使用AVX2执行8列对齐的float32 9/7垂直逆变换单步融合提升
//
//go:noescape
func lift97ColInvStepF32AVX2(outEven, outOdd, loSrc, hiSrc, state *float32, cols int)

// lift97ColInvChunkF64AVX2 使用AVX2双路8列寄存器常驻状态批量执行float64 9/7垂直逆变换多步融合提升
//
//go:noescape
func lift97ColInvChunkF64AVX2(outBase, loBase, hiBase, state *float64, dataStrideBytes, loStrideBytes, cols, steps int)

// lift97ColInvChunkF32AVX2 使用AVX2双路16列寄存器常驻状态批量执行float32 9/7垂直逆变换多步融合提升
//
//go:noescape
func lift97ColInvChunkF32AVX2(outBase, loBase, hiBase, state *float32, dataStrideBytes, loStrideBytes, cols, steps int)

// ictForwardF32AVX2 使用AVX2处理8对齐长度的float32不可逆分量正变换
//
//go:noescape
func ictForwardF32AVX2(rp, gp, bp *float32, n int)

// lift97HorizForward1RowF32AVX2 使用AVX2单趟8对对齐融合执行单行交错float32水平9/7正变换并缩放分区输出
//
//go:noescape
func lift97HorizForward1RowF32AVX2(dstLo, dstHi, src, state *float32, count int)

// lift97ColFwdChunkF32AVX2 使用AVX2双路16列寄存器常驻状态批量执行float32 9/7垂直正变换多步融合提升
//
//go:noescape
func lift97ColFwdChunkF32AVX2(outLoBase, outHiBase, srcBase, state *float32, dataStrideBytes, hiStrideBytes, cols, steps int)

// loadEncodeStripeI32AVX2 使用AVX2将4列对齐的4行int32无损系数转置写入条带列优先幅度与符号列状态
//
//go:noescape
func loadEncodeStripeI32AVX2(r0, r1, r2, r3 *int32, sCols, mStripe *uint32, n int, limit32 int32, needRates int, res *loadStripeResult) bool

// loadEncodeStripeF32AVX2 使用AVX2将4列对齐的4行float32子带系数量化并转置写入条带列优先幅度与符号列状态
//
//go:noescape
func loadEncodeStripeF32AVX2(r0, r1, r2, r3 *float32, sCols, mStripe *uint32, n int, invScale, limitF float32, needRates int, res *loadStripeResult) bool

// loadEncodeStripeF64AVX2 使用AVX2将4列对齐的4行float64子带系数精确除法量化并转置写入条带列优先幅度与符号列状态
//
//go:noescape
func loadEncodeStripeF64AVX2(r0, r1, r2, r3 *float64, sCols, mStripe *uint32, n int, scale, limitF float64, needRates int, res *loadStripeResult) bool

// quantizeSRGBChunk255AVX2 使用AVX2无分支执行4像素对齐的8位不透明sRGB零误差批量量化
//
//go:noescape
func quantizeSRGBChunk255AVX2(dst *byte, rp, gp, bp *float64, base *uint8, edge *float64, n int)

// lift97ColInvChunkF32RollingAVX2 使用AVX2双路16列寄存器常驻状态批量执行滚动窗口float32 9/7垂直逆变换
//
//go:noescape
func lift97ColInvChunkF32RollingAVX2(outBase, loBase, hiBase, state *float32, outStrideBytes, waveStrideBytes, cols, steps int)

// lift97ColFwdChunkF64AVX2 使用AVX2双路8列寄存器常驻状态批量执行float64 9/7垂直正变换多步融合提升与缩放
//
//go:noescape
func lift97ColFwdChunkF64AVX2(outLoBase, outHiBase, srcBase, state *float64, dataStrideBytes, hiStrideBytes, cols, steps int)

// bswapU16AVX2 使用AVX2执行16对齐元素数的uint16字节序翻转
//
//go:noescape
func bswapU16AVX2(dst, src *byte, n int)

// bswapU16SSE2 使用SSE2执行8对齐元素数的uint16字节序翻转
//
//go:noescape
func bswapU16SSE2(dst, src *byte, n int)

// packRGBU16ToRGBA64OpaqueAVX2 使用AVX2执行16对齐像素数的16位RGB字节序翻转与不透明RGBA64打包
//
//go:noescape
func packRGBU16ToRGBA64OpaqueAVX2(dst, rp, gp, bp *byte, n int)

// packRGBU16ToRGBA64OpaqueSSE2 使用SSE2执行8对齐像素数的16位RGB字节序翻转与不透明RGBA64打包
//
//go:noescape
func packRGBU16ToRGBA64OpaqueSSE2(dst, rp, gp, bp *byte, n int)

// packRGBAU16ToRGBA64AVX2 使用AVX2执行16对齐像素数的16位RGBA字节序翻转与RGBA64打包
//
//go:noescape
func packRGBAU16ToRGBA64AVX2(dst, rp, gp, bp, ap *byte, n int)

// packRGBAU16ToRGBA64SSE2 使用SSE2执行8对齐像素数的16位RGBA字节序翻转与RGBA64打包
//
//go:noescape
func packRGBAU16ToRGBA64SSE2(dst, rp, gp, bp, ap *byte, n int)

// scale12ToU16BEAVX2 使用AVX2执行16对齐元素数的12位到16位无损缩放与字节序翻转
//
//go:noescape
func scale12ToU16BEAVX2(dst, src *byte, n int)

// scale12ToU16BESSE2 使用SSE2执行8对齐元素数的12位到16位无损缩放与字节序翻转
//
//go:noescape
func scale12ToU16BESSE2(dst, src *byte, n int)

// packRGB12ToRGBA64OpaqueAVX2 使用AVX2执行16对齐像素数的12位RGB无损缩放与不透明RGBA64打包
//
//go:noescape
func packRGB12ToRGBA64OpaqueAVX2(dst, rp, gp, bp *byte, n int)

// packRGB12ToRGBA64OpaqueSSE2 使用SSE2执行8对齐像素数的12位RGB无损缩放与不透明RGBA64打包
//
//go:noescape
func packRGB12ToRGBA64OpaqueSSE2(dst, rp, gp, bp *byte, n int)

// packRGBA12ToRGBA64AVX2 使用AVX2执行16对齐像素数的12位RGBA无损缩放与RGBA64打包
//
//go:noescape
func packRGBA12ToRGBA64AVX2(dst, rp, gp, bp, ap *byte, n int)

// packRGBA12ToRGBA64SSE2 使用SSE2执行8对齐像素数的12位RGBA无损缩放与RGBA64打包
//
//go:noescape
func packRGBA12ToRGBA64SSE2(dst, rp, gp, bp, ap *byte, n int)

// iccMatrix3x3F64AVX2 使用AVX2执行4对齐长度的3x3 ICC线性矩阵float64行向量乘加
//
//go:noescape
func iccMatrix3x3F64AVX2(dstR, dstG, dstB, srcR, srcG, srcB, mat *float64, n int)

// iccMatrix3x3F64SSE2 使用SSE2执行2对齐长度的3x3 ICC线性矩阵float64行向量乘加
//
//go:noescape
func iccMatrix3x3F64SSE2(dstR, dstG, dstB, srcR, srcG, srcB, mat *float64, n int)

// lift53InvPredictI32SSE2 使用SSE2执行4对齐长度的5/3逆变换偶位预测行
//
//go:noescape
func lift53InvPredictI32SSE2(dst, a, b *int32, n int)

// lift53InvUpdateI32SSE2 使用SSE2执行4对齐长度的5/3逆变换奇位更新行
//
//go:noescape
func lift53InvUpdateI32SSE2(dst, a, b *int32, n int)

// lift53FwdUpdateI32SSE2 使用SSE2执行4对齐长度的5/3正变换偶位更新行
//
//go:noescape
func lift53FwdUpdateI32SSE2(dst, a, b *int32, n int)

// lift53InvPredictOutI32SSE2 使用SSE2执行4对齐长度的5/3逆变换偶位预测异地输出行
//
//go:noescape
func lift53InvPredictOutI32SSE2(dst, src, a, b *int32, n int)

// lift53InvUpdateOutI32SSE2 使用SSE2执行4对齐长度的5/3逆变换奇位更新异地输出行
//
//go:noescape
func lift53InvUpdateOutI32SSE2(dst, src, a, b *int32, n int)

// lift53FwdPredictOutI32SSE2 使用SSE2执行4对齐长度的5/3正变换奇位预测异地输出行
//
//go:noescape
func lift53FwdPredictOutI32SSE2(dst, src, a, b *int32, n int)

// lift53FwdUpdateOutI32SSE2 使用SSE2执行4对齐长度的5/3正变换偶位更新异地输出行
//
//go:noescape
func lift53FwdUpdateOutI32SSE2(dst, src, a, b *int32, n int)

// scaleCopyF32SSE2 使用SSE2执行4对齐长度的float32行缩放复制
//
//go:noescape
func scaleCopyF32SSE2(dst, src *float32, n int, factor float32)

// lift97F32SSE2 使用SSE2执行4对齐长度的float32 9/7垂直提升行
//
//go:noescape
func lift97F32SSE2(dst, a, b *float32, n int, factor float32)

// lift97OutF32SSE2 使用SSE2执行4对齐长度的float32 9/7异地输出提升行
//
//go:noescape
func lift97OutF32SSE2(dst, src, a, b *float32, n int, factor float32)

// scaleCopyF64SSE2 使用SSE2执行2对齐长度的float64行缩放复制
//
//go:noescape
func scaleCopyF64SSE2(dst, src *float64, n int, factor float64)

// lift97F64SSE2 使用SSE2执行2对齐长度的float64 9/7垂直提升行
//
//go:noescape
func lift97F64SSE2(dst, a, b *float64, n int, factor float64)

// lift97OutF64SSE2 使用SSE2执行2对齐长度的float64 9/7异地输出提升行
//
//go:noescape
func lift97OutF64SSE2(dst, src, a, b *float64, n int, factor float64)

// rctInverseI32SSE2 使用SSE2执行4对齐长度的int32 RCT逆变换
//
//go:noescape
func rctInverseI32SSE2(y, cb, cr *int32, n int)

// rctForwardI32SSE2 使用SSE2执行4对齐长度的int32 RCT正变换
//
//go:noescape
func rctForwardI32SSE2(rp, gp, bp *int32, n int)

// ictInverseF32SSE2 使用SSE2执行4对齐长度的float32 ICT逆变换
//
//go:noescape
func ictInverseF32SSE2(y, cb, cr *float32, n int)

// ictInverseF64SSE2 使用SSE2执行2对齐长度的float64 ICT逆变换
//
//go:noescape
func ictInverseF64SSE2(y, cb, cr *float64, n int)

// ictForwardF64SSE2 使用SSE2执行2对齐长度的float64 ICT正变换
//
//go:noescape
func ictForwardF64SSE2(rp, gp, bp *float64, n int)

// packRGBU8ToRGBAOpaqueSSE2 使用SSE2执行16对齐长度的8位RGB字节到不透明RGBA打包
//
//go:noescape
func packRGBU8ToRGBAOpaqueSSE2(dst, rp, gp, bp *byte, n int)

// packRGBAU8ToRGBASSE2 使用SSE2执行16对齐长度的8位RGBA字节打包
//
//go:noescape
func packRGBAU8ToRGBASSE2(dst, rp, gp, bp, ap *byte, n int)

// simdLift53InvPredictRowI32 优先通过AVX2与SSE2执行单行5/3垂直逆变换偶位预测
// 入参: dst 目标偶位行, a 上相邻奇位行, b 下相邻奇位行
func simdLift53InvPredictRowI32(dst, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = b[n-1]
	i := 0
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift53InvPredictI32AVX2(&dst[0], &a[0], &b[0], n8)
		i = n8
	} else if n >= 4 {
		n4 := n &^ 3
		lift53InvPredictI32SSE2(&dst[0], &a[0], &b[0], n4)
		i = n4
	}
	if i < n {
		lift53InvPredictRowGeneric(dst[i:], a[i:], b[i:])
	}
}

// simdLift53InvUpdateRowI32 优先通过AVX2与SSE2执行单行5/3垂直逆变换奇位更新
// 入参: dst 目标奇位行, a 上相邻偶位行, b 下相邻偶位行
func simdLift53InvUpdateRowI32(dst, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = b[n-1]
	i := 0
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift53InvUpdateI32AVX2(&dst[0], &a[0], &b[0], n8)
		i = n8
	} else if n >= 4 {
		n4 := n &^ 3
		lift53InvUpdateI32SSE2(&dst[0], &a[0], &b[0], n4)
		i = n4
	}
	if i < n {
		lift53InvUpdateRowGeneric(dst[i:], a[i:], b[i:])
	}
}

// simdLift53FwdUpdateRowI32 优先通过AVX2与SSE2执行单行5/3垂直正变换偶位更新
// 入参: dst 目标偶位行, a 上相邻奇位行, b 下相邻奇位行
func simdLift53FwdUpdateRowI32(dst, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = b[n-1]
	i := 0
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift53FwdUpdateI32AVX2(&dst[0], &a[0], &b[0], n8)
		i = n8
	} else if n >= 4 {
		n4 := n &^ 3
		lift53FwdUpdateI32SSE2(&dst[0], &a[0], &b[0], n4)
		i = n4
	}
	if i < n {
		lift53FwdUpdateRowGeneric(dst[i:], a[i:], b[i:])
	}
}

// simdLift53InvPredictOutRowI32 优先通过AVX2与SSE2执行单行5/3逆变换偶位预测异地写出
// 入参: dst 目标输出行, src 源偶位行, a 上相邻奇位行, b 下相邻奇位行
func simdLift53InvPredictOutRowI32(dst, src, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	i := 0
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift53InvPredictOutI32AVX2(&dst[0], &src[0], &a[0], &b[0], n8)
		i = n8
	} else if n >= 4 {
		n4 := n &^ 3
		lift53InvPredictOutI32SSE2(&dst[0], &src[0], &a[0], &b[0], n4)
		i = n4
	}
	if i < n {
		lift53InvPredictOutRowGeneric(dst[i:], src[i:], a[i:], b[i:])
	}
}

// simdLift53InvUpdateOutRowI32 优先通过AVX2与SSE2执行单行5/3逆变换奇位更新异地写出
// 入参: dst 目标输出行, src 源奇位行, a 上相邻偶位行, b 下相邻偶位行
func simdLift53InvUpdateOutRowI32(dst, src, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	i := 0
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift53InvUpdateOutI32AVX2(&dst[0], &src[0], &a[0], &b[0], n8)
		i = n8
	} else if n >= 4 {
		n4 := n &^ 3
		lift53InvUpdateOutI32SSE2(&dst[0], &src[0], &a[0], &b[0], n4)
		i = n4
	}
	if i < n {
		lift53InvUpdateOutRowGeneric(dst[i:], src[i:], a[i:], b[i:])
	}
}

// simdLift53FwdPredictOutRowI32 优先通过AVX2与SSE2执行单行5/3正变换奇位预测异地写出
// 入参: dst 目标输出行, src 源奇位行, a 上相邻偶位行, b 下相邻偶位行
func simdLift53FwdPredictOutRowI32(dst, src, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	i := 0
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift53FwdPredictOutI32AVX2(&dst[0], &src[0], &a[0], &b[0], n8)
		i = n8
	} else if n >= 4 {
		n4 := n &^ 3
		lift53FwdPredictOutI32SSE2(&dst[0], &src[0], &a[0], &b[0], n4)
		i = n4
	}
	if i < n {
		lift53FwdPredictOutRowGeneric(dst[i:], src[i:], a[i:], b[i:])
	}
}

// simdLift53FwdUpdateOutRowI32 优先通过AVX2与SSE2执行单行5/3正变换偶位更新异地写出
// 入参: dst 目标输出行, src 源偶位行, a 上相邻奇位行, b 下相邻奇位行
func simdLift53FwdUpdateOutRowI32(dst, src, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	i := 0
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift53FwdUpdateOutI32AVX2(&dst[0], &src[0], &a[0], &b[0], n8)
		i = n8
	} else if n >= 4 {
		n4 := n &^ 3
		lift53FwdUpdateOutI32SSE2(&dst[0], &src[0], &a[0], &b[0], n4)
		i = n4
	}
	if i < n {
		lift53FwdUpdateOutRowGeneric(dst[i:], src[i:], a[i:], b[i:])
	}
}

// simdLift53InvUpdateInterleaveI32 优先通过AVX2执行5/3水平逆变换奇位更新并交错写回
// 入参: dst 交错目标行, hi 高频输入, loA 左侧低频, loB 右侧低频, hiFirst 高频是否位于偶位
func simdLift53InvUpdateInterleaveI32(dst, hi, loA, loB []int32, hiFirst bool) {
	n := len(hi)
	if n == 0 {
		return
	}
	_ = dst[n*2-1]
	_ = loA[n-1]
	_ = loB[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		hf := 0
		if hiFirst {
			hf = 1
		}
		lift53InvUpdateInterleaveI32AVX2(&dst[0], &hi[0], &loA[0], &loB[0], n8, hf)
		if n8 < n {
			lift53InvUpdateInterleaveGeneric(dst[n8*2:], hi[n8:], loA[n8:], loB[n8:], hiFirst)
		}
		return
	}
	lift53InvUpdateInterleaveGeneric(dst, hi, loA, loB, hiFirst)
}

// simdDeinterleaveI32 优先通过AVX2将交错int32行拆分为偶位与奇位切片
// 入参: evenDst 偶位输出, oddDst 奇位输出, src 交错输入
func simdDeinterleaveI32(evenDst, oddDst, src []int32) {
	n := len(evenDst)
	if n == 0 {
		return
	}
	_ = oddDst[n-1]
	_ = src[n*2-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		deinterleaveI32AVX2(&evenDst[0], &oddDst[0], &src[0], n8)
		if n8 < n {
			deinterleaveI32Generic(evenDst[n8:], oddDst[n8:], src[n8*2:])
		}
		return
	}
	deinterleaveI32Generic(evenDst, oddDst, src)
}

// simdScaleCopyRowF32 优先通过AVX2与SSE2执行float32整行缩放复制
// 入参: dst 目标行, src 源行, factor 缩放系数
func simdScaleCopyRowF32(dst, src []float32, factor float32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	i := 0
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		scaleCopyF32AVX2(&dst[0], &src[0], n8, factor)
		i = n8
	} else if n >= 4 {
		n4 := n &^ 3
		scaleCopyF32SSE2(&dst[0], &src[0], n4, factor)
		i = n4
	}
	if i < n {
		scaleCopyRowF32Generic(dst[i:], src[i:], factor)
	}
}

// simdLift97RowF32 优先通过AVX2与SSE2执行单行float32 9/7垂直提升
// 入参: dst 目标行, a 上相邻行, b 下相邻行, factor 提升系数
func simdLift97RowF32(dst, a, b []float32, factor float32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = b[n-1]
	i := 0
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift97F32AVX2(&dst[0], &a[0], &b[0], n8, factor)
		i = n8
	} else if n >= 4 {
		n4 := n &^ 3
		lift97F32SSE2(&dst[0], &a[0], &b[0], n4, factor)
		i = n4
	}
	if i < n {
		lift97RowF32Generic(dst[i:], a[i:], b[i:], factor)
	}
}

// simdLift97OutRowF32 优先通过AVX2与SSE2执行单行float32 9/7提升并异地写出
// 入参: dst 目标输出行, src 源行, a 上相邻行, b 下相邻行, factor 提升系数
func simdLift97OutRowF32(dst, src, a, b []float32, factor float32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	i := 0
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift97OutF32AVX2(&dst[0], &src[0], &a[0], &b[0], n8, factor)
		i = n8
	} else if n >= 4 {
		n4 := n &^ 3
		lift97OutF32SSE2(&dst[0], &src[0], &a[0], &b[0], n4, factor)
		i = n4
	}
	if i < n {
		lift97OutRowF32Generic(dst[i:], src[i:], a[i:], b[i:], factor)
	}
}

// simdLift97InterleaveF32 优先通过AVX2执行float32 9/7末步提升并交错写回
// 入参: dst 交错目标行, hi 高频输入, loA 左侧低频, loB 右侧低频, factor 提升系数, hiFirst 高频是否位于偶位
func simdLift97InterleaveF32(dst, hi, loA, loB []float32, factor float32, hiFirst bool) {
	n := len(hi)
	if n == 0 {
		return
	}
	_ = dst[n*2-1]
	_ = loA[n-1]
	_ = loB[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		hf := 0
		if hiFirst {
			hf = 1
		}
		lift97InterleaveF32AVX2(&dst[0], &hi[0], &loA[0], &loB[0], n8, hf, factor)
		if n8 < n {
			lift97InterleaveF32Generic(dst[n8*2:], hi[n8:], loA[n8:], loB[n8:], factor, hiFirst)
		}
		return
	}
	lift97InterleaveF32Generic(dst, hi, loA, loB, factor, hiFirst)
}

// simdDeinterleaveScaleF32 优先通过AVX2单遍解交错并缩放float32行
// 入参: evenDst 偶位输出, oddDst 奇位输出, src 交错输入, evenScale 偶位系数, oddScale 奇位系数
func simdDeinterleaveScaleF32(evenDst, oddDst, src []float32, evenScale, oddScale float32) {
	n := len(evenDst)
	if n == 0 {
		return
	}
	_ = oddDst[n-1]
	_ = src[n*2-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		deinterleaveScaleF32AVX2(&evenDst[0], &oddDst[0], &src[0], n8, evenScale, oddScale)
		if n8 < n {
			deinterleaveScaleF32Generic(evenDst[n8:], oddDst[n8:], src[n8*2:], evenScale, oddScale)
		}
		return
	}
	deinterleaveScaleF32Generic(evenDst, oddDst, src, evenScale, oddScale)
}

// simdScaleCopyRowF64 优先通过AVX2与SSE2执行float64整行缩放复制
// 入参: dst 目标行, src 源行, factor 缩放系数
func simdScaleCopyRowF64(dst, src []float64, factor float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	i := 0
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		scaleCopyF64AVX2(&dst[0], &src[0], n4, factor)
		i = n4
	} else if n >= 2 {
		n2 := n &^ 1
		scaleCopyF64SSE2(&dst[0], &src[0], n2, factor)
		i = n2
	}
	if i < n {
		scaleCopyRowF64Generic(dst[i:], src[i:], factor)
	}
}

// simdLift97RowF64 优先通过AVX2与SSE2执行单行float64 9/7垂直提升
// 入参: dst 目标行, a 上相邻行, b 下相邻行, factor 提升系数
func simdLift97RowF64(dst, a, b []float64, factor float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = b[n-1]
	i := 0
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		lift97F64AVX2(&dst[0], &a[0], &b[0], n4, factor)
		i = n4
	} else if n >= 2 {
		n2 := n &^ 1
		lift97F64SSE2(&dst[0], &a[0], &b[0], n2, factor)
		i = n2
	}
	if i < n {
		lift97RowF64Generic(dst[i:], a[i:], b[i:], factor)
	}
}

// simdLift97OutRowF64 优先通过AVX2与SSE2执行单行float64 9/7提升并异地写出
// 入参: dst 目标输出行, src 源行, a 上相邻行, b 下相邻行, factor 提升系数
func simdLift97OutRowF64(dst, src, a, b []float64, factor float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	i := 0
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		lift97OutF64AVX2(&dst[0], &src[0], &a[0], &b[0], n4, factor)
		i = n4
	} else if n >= 2 {
		n2 := n &^ 1
		lift97OutF64SSE2(&dst[0], &src[0], &a[0], &b[0], n2, factor)
		i = n2
	}
	if i < n {
		lift97OutRowF64Generic(dst[i:], src[i:], a[i:], b[i:], factor)
	}
}

// simdLift97InterleaveF64 优先通过AVX2执行float64 9/7末步提升并交错写回
// 入参: dst 交错目标行, hi 高频输入, loA 左侧低频, loB 右侧低频, factor 提升系数, hiFirst 高频是否位于偶位
func simdLift97InterleaveF64(dst, hi, loA, loB []float64, factor float64, hiFirst bool) {
	n := len(hi)
	if n == 0 {
		return
	}
	_ = dst[n*2-1]
	_ = loA[n-1]
	_ = loB[n-1]
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		hf := 0
		if hiFirst {
			hf = 1
		}
		lift97InterleaveF64AVX2(&dst[0], &hi[0], &loA[0], &loB[0], n4, hf, factor)
		if n4 < n {
			lift97InterleaveF64Generic(dst[n4*2:], hi[n4:], loA[n4:], loB[n4:], factor, hiFirst)
		}
		return
	}
	lift97InterleaveF64Generic(dst, hi, loA, loB, factor, hiFirst)
}

// simdDeinterleaveScaleF64 优先通过AVX2单遍解交错并缩放float64行
// 入参: evenDst 偶位输出, oddDst 奇位输出, src 交错输入, evenScale 偶位系数, oddScale 奇位系数
func simdDeinterleaveScaleF64(evenDst, oddDst, src []float64, evenScale, oddScale float64) {
	n := len(evenDst)
	if n == 0 {
		return
	}
	_ = oddDst[n-1]
	_ = src[n*2-1]
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		deinterleaveScaleF64AVX2(&evenDst[0], &oddDst[0], &src[0], n4, evenScale, oddScale)
		if n4 < n {
			deinterleaveScaleF64Generic(evenDst[n4:], oddDst[n4:], src[n4*2:], evenScale, oddScale)
		}
		return
	}
	deinterleaveScaleF64Generic(evenDst, oddDst, src, evenScale, oddScale)
}

// simdDeinterleaveF64 优先通过AVX2将交错float64行拆分为偶位与奇位切片
// 入参: evenDst 偶位输出, oddDst 奇位输出, src 交错输入
func simdDeinterleaveF64(evenDst, oddDst, src []float64) {
	n := len(evenDst)
	if n == 0 {
		return
	}
	_ = oddDst[n-1]
	_ = src[n*2-1]
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		deinterleaveF64AVX2(&evenDst[0], &oddDst[0], &src[0], n4)
		if n4 < n {
			deinterleaveF64Generic(evenDst[n4:], oddDst[n4:], src[n4*2:])
		}
		return
	}
	deinterleaveF64Generic(evenDst, oddDst, src)
}

// simdRCTInverseI32 优先通过AVX2与SSE2执行int32可逆分量逆变换
// 入参: y 亮度/红输出平面, cb 蓝差/绿输出平面, cr 红差/蓝输出平面
func simdRCTInverseI32(y, cb, cr []int32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = cb[n-1]
	_ = cr[n-1]
	i := 0
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		rctInverseI32AVX2(&y[0], &cb[0], &cr[0], n8)
		i = n8
	} else if n >= 4 {
		n4 := n &^ 3
		rctInverseI32SSE2(&y[0], &cb[0], &cr[0], n4)
		i = n4
	}
	if i < n {
		rctInverseI32Generic(y[i:], cb[i:], cr[i:])
	}
}

// simdRCTForwardI32 优先通过AVX2与SSE2执行int32可逆分量正变换
// 入参: r 红/亮度输出平面, g 绿/蓝差输出平面, b 蓝/红差输出平面
func simdRCTForwardI32(r, g, b []int32) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = g[n-1]
	_ = b[n-1]
	i := 0
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		rctForwardI32AVX2(&r[0], &g[0], &b[0], n8)
		i = n8
	} else if n >= 4 {
		n4 := n &^ 3
		rctForwardI32SSE2(&r[0], &g[0], &b[0], n4)
		i = n4
	}
	if i < n {
		rctForwardI32Generic(r[i:], g[i:], b[i:])
	}
}

// simdStoreComponentI32ToU8 优先通过AVX2将int32样本裁剪偏移写入8位分量行
// 入参: dst 目标字节行, src 源int32行, lo 裁剪下界, hi 裁剪上界, off 直流偏移
func simdStoreComponentI32ToU8(dst []byte, src []int32, lo, hi, off int32) {
	n := len(src)
	if n == 0 {
		return
	}
	_ = dst[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		storeComponentI32ToU8AVX2(&dst[0], &src[0], n8, lo, hi, off)
		if n8 < n {
			storeComponentI32ToU8Generic(dst[n8:], src[n8:], lo, hi, off)
		}
		return
	}
	storeComponentI32ToU8Generic(dst, src, lo, hi, off)
}

// simdStoreComponentI32ToU16 优先通过AVX2将int32样本裁剪偏移按小端写入16位分量行
// 入参: dst 目标字节行, src 源int32行, lo 裁剪下界, hi 裁剪上界, off 直流偏移
func simdStoreComponentI32ToU16(dst []byte, src []int32, lo, hi, off int32) {
	n := len(src)
	if n == 0 {
		return
	}
	_ = dst[n*2-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		storeComponentI32ToU16AVX2(&dst[0], &src[0], n8, lo, hi, off)
		if n8 < n {
			storeComponentI32ToU16Generic(dst[n8*2:], src[n8:], lo, hi, off)
		}
		return
	}
	storeComponentI32ToU16Generic(dst, src, lo, hi, off)
}

// simdStoreComponentF32ToU8 优先通过AVX2将float32样本裁剪舍入写入8位分量行
// 入参: dst 目标字节行, src 源float32行, fLo 裁剪下界, fHi 裁剪上界, fOff 直流偏移, fBias 非负平移量, bias32 整数回移量
func simdStoreComponentF32ToU8(dst []byte, src []float32, fLo, fHi, fOff, fBias float32, bias32 int32) {
	n := len(src)
	if n == 0 {
		return
	}
	_ = dst[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		storeComponentF32ToU8AVX2(&dst[0], &src[0], n8, fLo, fHi, fOff, fBias, bias32)
		if n8 < n {
			storeComponentF32ToU8Generic(dst[n8:], src[n8:], fLo, fHi, fOff, fBias, bias32)
		}
		return
	}
	storeComponentF32ToU8Generic(dst, src, fLo, fHi, fOff, fBias, bias32)
}

// simdStoreComponentF32ToU16 优先通过AVX2将float32样本裁剪舍入按小端写入16位分量行
// 入参: dst 目标字节行, src 源float32行, fLo 裁剪下界, fHi 裁剪上界, fOff 直流偏移, fBias 非负平移量, bias32 整数回移量
func simdStoreComponentF32ToU16(dst []byte, src []float32, fLo, fHi, fOff, fBias float32, bias32 int32) {
	n := len(src)
	if n == 0 {
		return
	}
	_ = dst[n*2-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		storeComponentF32ToU16AVX2(&dst[0], &src[0], n8, fLo, fHi, fOff, fBias, bias32)
		if n8 < n {
			storeComponentF32ToU16Generic(dst[n8*2:], src[n8:], fLo, fHi, fOff, fBias, bias32)
		}
		return
	}
	storeComponentF32ToU16Generic(dst, src, fLo, fHi, fOff, fBias, bias32)
}

// simdICTInverseF32 优先通过AVX2与SSE2执行float32不可逆分量逆变换
// 入参: y 亮度/红输出平面, cb 蓝差/绿输出平面, cr 红差/蓝输出平面
func simdICTInverseF32(y, cb, cr []float32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = cb[n-1]
	_ = cr[n-1]
	i := 0
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		ictInverseF32AVX2(&y[0], &cb[0], &cr[0], n8)
		i = n8
	} else if n >= 4 {
		n4 := n &^ 3
		ictInverseF32SSE2(&y[0], &cb[0], &cr[0], n4)
		i = n4
	}
	if i < n {
		ictInverseF32Generic(y[i:], cb[i:], cr[i:])
	}
}

// simdSYCC444ToRGBAOpaque 优先通过AVX2执行8位4:4:4不透明sYCC行转换，不足8像素部分回退纯Go
// 入参: dst 目标RGBA行字节, y Y分量行, cb Cb分量行, cr Cr分量行
func simdSYCC444ToRGBAOpaque(dst, y, cb, cr []byte) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = cb[n-1]
	_ = cr[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		sycc444ToRGBAOpaqueAVX2(&dst[0], &y[0], &cb[0], &cr[0], n8)
		if n8 < n {
			sycc444ToRGBAOpaqueGeneric(dst[n8*4:], y[n8:], cb[n8:], cr[n8:])
		}
		return
	}
	sycc444ToRGBAOpaqueGeneric(dst, y, cb, cr)
}

// simdSYCC420ToRGBAOpaque 优先通过AVX2执行8位4:2:0不透明sYCC偶对齐行转换，不足8像素部分回退纯Go
// 入参: dst 目标RGBA行字节, y 长度为2*m的Y分量行, cb 长度为m的Cb分量行, cr 长度为m的Cr分量行
func simdSYCC420ToRGBAOpaque(dst, y, cb, cr []byte) {
	n := len(y) &^ 1
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = cb[(n>>1)-1]
	_ = cr[(n>>1)-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		sycc420ToRGBAOpaqueAVX2(&dst[0], &y[0], &cb[0], &cr[0], n8)
		if n8 < n {
			sycc420ToRGBAOpaqueGeneric(dst[n8*4:], y[n8:n], cb[n8>>1:], cr[n8>>1:])
		}
		return
	}
	sycc420ToRGBAOpaqueGeneric(dst, y[:n], cb, cr)
}

// simdSYCC444ToRGBA 优先通过AVX2执行8位4:4:4带Alpha sYCC行转换，不足8像素部分回退纯Go
// 入参: dst 目标RGBA行字节, y Y分量行, cb Cb分量行, cr Cr分量行, alpha Alpha分量行
func simdSYCC444ToRGBA(dst, y, cb, cr, alpha []byte) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = cb[n-1]
	_ = cr[n-1]
	_ = alpha[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		sycc444ToRGBAAVX2(&dst[0], &y[0], &cb[0], &cr[0], &alpha[0], n8)
		if n8 < n {
			sycc444ToRGBAGeneric(dst[n8*4:], y[n8:], cb[n8:], cr[n8:], alpha[n8:])
		}
		return
	}
	sycc444ToRGBAGeneric(dst, y, cb, cr, alpha)
}

// simdSYCC420ToRGBA 优先通过AVX2执行8位4:2:0带Alpha sYCC偶对齐行转换，不足8像素部分回退纯Go
// 入参: dst 目标RGBA行字节, y 长度为2*m的Y分量行, cb 长度为m的Cb分量行, cr 长度为m的Cr分量行, alpha 长度为2*m的Alpha分量行
func simdSYCC420ToRGBA(dst, y, cb, cr, alpha []byte) {
	n := len(y) &^ 1
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = cb[(n>>1)-1]
	_ = cr[(n>>1)-1]
	_ = alpha[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		sycc420ToRGBAAVX2(&dst[0], &y[0], &cb[0], &cr[0], &alpha[0], n8)
		if n8 < n {
			sycc420ToRGBAGeneric(dst[n8*4:], y[n8:n], cb[n8>>1:], cr[n8>>1:], alpha[n8:n])
		}
		return
	}
	sycc420ToRGBAGeneric(dst, y[:n], cb, cr, alpha[:n])
}

// simdSYCCRGBAInPlace 优先通过AVX2原地将RGBA行中的YCbCr三字节转换为RGB并保留Alpha字节
// 入参: pix 4字节像素行切片
func simdSYCCRGBAInPlace(pix []byte) {
	n := len(pix) >> 2
	if n == 0 {
		return
	}
	_ = pix[n*4-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		syccRGBAInPlaceAVX2(&pix[0], n8)
		if n8 < n {
			syccRGBAInPlaceGeneric(pix[n8*4 : n*4])
		}
		return
	}
	syccRGBAInPlaceGeneric(pix[:n*4])
}

// simdPackRGBI32ToRGBAOpaque 优先通过AVX2将8位无符号偏置int32三分量样本直写不透明RGBA行
// 入参: dst 目标RGBA行字节, r 红通道样本, g 绿通道样本, b 蓝通道样本
func simdPackRGBI32ToRGBAOpaque(dst []byte, r, g, b []int32) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = g[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		packRGBI32ToRGBAOpaqueAVX2(&dst[0], &r[0], &g[0], &b[0], n8)
		if n8 < n {
			packRGBI32ToRGBAOpaqueGeneric(dst[n8*4:], r[n8:], g[n8:], b[n8:])
		}
		return
	}
	packRGBI32ToRGBAOpaqueGeneric(dst, r, g, b)
}

// simdPackRGBF32ToRGBAOpaque 优先通过AVX2将8位无符号偏置float32三分量样本直写不透明RGBA行
// 入参: dst 目标RGBA行字节, r 红通道样本, g 绿通道样本, b 蓝通道样本
func simdPackRGBF32ToRGBAOpaque(dst []byte, r, g, b []float32) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = g[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		packRGBF32ToRGBAOpaqueAVX2(&dst[0], &r[0], &g[0], &b[0], n8)
		if n8 < n {
			packRGBF32ToRGBAOpaqueGeneric(dst[n8*4:], r[n8:], g[n8:], b[n8:])
		}
		return
	}
	packRGBF32ToRGBAOpaqueGeneric(dst, r, g, b)
}

// simdPackRGBAI32ToRGBA 优先通过AVX2将8位无符号偏置int32四分量样本直写RGBA行
// 入参: dst 目标RGBA行字节, r 红通道样本, g 绿通道样本, b 蓝通道样本, a 透明通道样本
func simdPackRGBAI32ToRGBA(dst []byte, r, g, b, a []int32) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = g[n-1]
	_ = b[n-1]
	_ = a[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		packRGBAI32ToRGBAAVX2(&dst[0], &r[0], &g[0], &b[0], &a[0], n8)
		if n8 < n {
			packRGBAI32ToRGBAGeneric(dst[n8*4:], r[n8:], g[n8:], b[n8:], a[n8:])
		}
		return
	}
	packRGBAI32ToRGBAGeneric(dst, r, g, b, a)
}

// simdPackRGBAF32ToRGBA 优先通过AVX2将8位无符号偏置float32四分量样本直写RGBA行
// 入参: dst 目标RGBA行字节, r 红通道样本, g 绿通道样本, b 蓝通道样本, a 透明通道样本
func simdPackRGBAF32ToRGBA(dst []byte, r, g, b, a []float32) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = g[n-1]
	_ = b[n-1]
	_ = a[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		packRGBAF32ToRGBAAVX2(&dst[0], &r[0], &g[0], &b[0], &a[0], n8)
		if n8 < n {
			packRGBAF32ToRGBAGeneric(dst[n8*4:], r[n8:], g[n8:], b[n8:], a[n8:])
		}
		return
	}
	packRGBAF32ToRGBAGeneric(dst, r, g, b, a)
}

// simdRCTPackI32ToRGBAOpaque 优先通过AVX2单趟融合执行int32 RCT逆变换与不透明RGBA8打包
// 入参: dst 目标RGBA行字节, y 亮度样本, cb 蓝差样本, cr 红差样本
func simdRCTPackI32ToRGBAOpaque(dst []byte, y, cb, cr []int32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = cb[n-1]
	_ = cr[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		rctPackI32ToRGBAOpaqueAVX2(&dst[0], &y[0], &cb[0], &cr[0], n8)
		if n8 < n {
			rctPackI32ToRGBAOpaqueGeneric(dst[n8*4:], y[n8:], cb[n8:], cr[n8:])
		}
		return
	}
	rctPackI32ToRGBAOpaqueGeneric(dst, y, cb, cr)
}

// simdRCTPackI32ToRGBA 优先通过AVX2单趟融合执行int32 RCT逆变换与带Alpha的RGBA8打包
// 入参: dst 目标RGBA行字节, y 亮度样本, cb 蓝差样本, cr 红差样本, a 透明通道样本
func simdRCTPackI32ToRGBA(dst []byte, y, cb, cr, a []int32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = cb[n-1]
	_ = cr[n-1]
	_ = a[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		rctPackI32ToRGBAAVX2(&dst[0], &y[0], &cb[0], &cr[0], &a[0], n8)
		if n8 < n {
			rctPackI32ToRGBAGeneric(dst[n8*4:], y[n8:], cb[n8:], cr[n8:], a[n8:])
		}
		return
	}
	rctPackI32ToRGBAGeneric(dst, y, cb, cr, a)
}

// simdICTPackF32ToRGBAOpaque 优先通过AVX2单趟融合执行float32 ICT逆变换与不透明RGBA8打包
// 入参: dst 目标RGBA行字节, y 亮度样本, cb 蓝差样本, cr 红差样本
func simdICTPackF32ToRGBAOpaque(dst []byte, y, cb, cr []float32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = cb[n-1]
	_ = cr[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		ictPackF32ToRGBAOpaqueAVX2(&dst[0], &y[0], &cb[0], &cr[0], n8)
		if n8 < n {
			ictPackF32ToRGBAOpaqueGeneric(dst[n8*4:], y[n8:], cb[n8:], cr[n8:])
		}
		return
	}
	ictPackF32ToRGBAOpaqueGeneric(dst, y, cb, cr)
}

// simdICTPackF32ToRGBA 优先通过AVX2单趟融合执行float32 ICT逆变换与带Alpha的RGBA8打包
// 入参: dst 目标RGBA行字节, y 亮度样本, cb 蓝差样本, cr 红差样本, a 透明通道样本
func simdICTPackF32ToRGBA(dst []byte, y, cb, cr, a []float32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = cb[n-1]
	_ = cr[n-1]
	_ = a[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		ictPackF32ToRGBAAVX2(&dst[0], &y[0], &cb[0], &cr[0], &a[0], n8)
		if n8 < n {
			ictPackF32ToRGBAGeneric(dst[n8*4:], y[n8:], cb[n8:], cr[n8:], a[n8:])
		}
		return
	}
	ictPackF32ToRGBAGeneric(dst, y, cb, cr, a)
}

// simdRCTStoreU8 优先通过AVX2单趟融合执行int32 RCT逆变换并写出三个8位分量行
// 入参: dst0 R目标行, dst1 G目标行, dst2 B目标行, y 亮度源行, cb 蓝差源行, cr 红差源行, lo 裁剪下界, hi 裁剪上界, off 直流偏移
func simdRCTStoreU8(dst0, dst1, dst2 []byte, y, cb, cr []int32, lo, hi, off int32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = dst0[n-1]
	_ = dst1[n-1]
	_ = dst2[n-1]
	_ = cb[n-1]
	_ = cr[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		rctStoreU8AVX2(&dst0[0], &dst1[0], &dst2[0], &y[0], &cb[0], &cr[0], n8, lo, hi, off)
		if n8 < n {
			rctStoreU8Generic(dst0[n8:], dst1[n8:], dst2[n8:], y[n8:], cb[n8:], cr[n8:], lo, hi, off)
		}
		return
	}
	rctStoreU8Generic(dst0, dst1, dst2, y, cb, cr, lo, hi, off)
}

// simdICTStoreU8 优先通过AVX2单趟融合执行float32 ICT逆变换并写出三个8位分量行
// 入参: dst0 R目标行, dst1 G目标行, dst2 B目标行, y 亮度源行, cb 蓝差源行, cr 红差源行, fLo 裁剪下界, fHi 裁剪上界, fOff 直流偏移, fBias 非负平移量, bias32 整数回移量
func simdICTStoreU8(dst0, dst1, dst2 []byte, y, cb, cr []float32, fLo, fHi, fOff, fBias float32, bias32 int32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = dst0[n-1]
	_ = dst1[n-1]
	_ = dst2[n-1]
	_ = cb[n-1]
	_ = cr[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		ictStoreU8AVX2(&dst0[0], &dst1[0], &dst2[0], &y[0], &cb[0], &cr[0], n8, fLo, fHi, fOff, fBias, bias32)
		if n8 < n {
			ictStoreU8Generic(dst0[n8:], dst1[n8:], dst2[n8:], y[n8:], cb[n8:], cr[n8:], fLo, fHi, fOff, fBias, bias32)
		}
		return
	}
	ictStoreU8Generic(dst0, dst1, dst2, y, cb, cr, fLo, fHi, fOff, fBias, bias32)
}

// simdPackRGBU8ToRGBAOpaque 优先通过AVX2与SSE2将8位三分量字节行打包写入不透明RGBA行
// 入参: dst 目标RGBA行字节, r 红通道行, g 绿通道行, b 蓝通道行
func simdPackRGBU8ToRGBAOpaque(dst, r, g, b []byte) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = g[n-1]
	_ = b[n-1]
	if n >= 16 {
		n16 := n &^ 15
		if simdHasAVX2 {
			packRGBU8ToRGBAOpaqueAVX2(&dst[0], &r[0], &g[0], &b[0], n16)
		} else {
			packRGBU8ToRGBAOpaqueSSE2(&dst[0], &r[0], &g[0], &b[0], n16)
		}
		if n16 < n {
			packRGBU8ToRGBAOpaqueGeneric(dst[n16*4:], r[n16:], g[n16:], b[n16:])
		}
		return
	}
	packRGBU8ToRGBAOpaqueGeneric(dst, r, g, b)
}

// simdPackRGBAU8ToRGBA 优先通过AVX2与SSE2将8位四分量字节行打包写入RGBA行
// 入参: dst 目标RGBA行字节, r 红通道行, g 绿通道行, b 蓝通道行, a 透明通道行
func simdPackRGBAU8ToRGBA(dst, r, g, b, a []byte) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = g[n-1]
	_ = b[n-1]
	_ = a[n-1]
	if n >= 16 {
		n16 := n &^ 15
		if simdHasAVX2 {
			packRGBAU8ToRGBAAVX2(&dst[0], &r[0], &g[0], &b[0], &a[0], n16)
		} else {
			packRGBAU8ToRGBASSE2(&dst[0], &r[0], &g[0], &b[0], &a[0], n16)
		}
		if n16 < n {
			packRGBAU8ToRGBAGeneric(dst[n16*4:], r[n16:], g[n16:], b[n16:], a[n16:])
		}
		return
	}
	packRGBAU8ToRGBAGeneric(dst, r, g, b, a)
}

// simdDeinterleaveRGBA8 优先通过AVX2或SSE2单趟解交错8位RGBA像素行到4个通道平面
// 入参: rDst 红通道目标行, gDst 绿通道目标行, bDst 蓝通道目标行, aDst 透明通道目标行, src 交错RGBA源行
func simdDeinterleaveRGBA8(rDst, gDst, bDst, aDst, src []byte) {
	n := len(rDst)
	if n == 0 {
		return
	}
	_ = gDst[n-1]
	_ = bDst[n-1]
	_ = aDst[n-1]
	_ = src[n*4-1]
	if n >= 16 {
		n16 := n &^ 15
		if simdHasAVX2 {
			deinterleaveRGBA8AVX2(&rDst[0], &gDst[0], &bDst[0], &aDst[0], &src[0], n16)
		} else {
			deinterleaveRGBA8SSE2(&rDst[0], &gDst[0], &bDst[0], &aDst[0], &src[0], n16)
		}
		if n16 < n {
			deinterleaveRGBA8Generic(rDst[n16:], gDst[n16:], bDst[n16:], aDst[n16:], src[n16*4:])
		}
		return
	}
	deinterleaveRGBA8Generic(rDst, gDst, bDst, aDst, src)
}

// simdICTInverseF64 优先通过AVX2与SSE2执行float64不可逆分量逆变换
// 入参: y 亮度/红输出平面, cb 蓝差/绿输出平面, cr 红差/蓝输出平面
func simdICTInverseF64(y, cb, cr []float64) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = cb[n-1]
	_ = cr[n-1]
	i := 0
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		ictInverseF64AVX2(&y[0], &cb[0], &cr[0], n4)
		i = n4
	} else if n >= 2 {
		n2 := n &^ 1
		ictInverseF64SSE2(&y[0], &cb[0], &cr[0], n2)
		i = n2
	}
	if i < n {
		ictInverseF64Generic(y[i:], cb[i:], cr[i:])
	}
}

// simdICTForwardF64 优先通过AVX2与SSE2执行float64不可逆分量正变换
// 入参: r 红/亮度输出平面, g 绿/蓝差输出平面, b 蓝/红差输出平面
func simdICTForwardF64(r, g, b []float64) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = g[n-1]
	_ = b[n-1]
	i := 0
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		ictForwardF64AVX2(&r[0], &g[0], &b[0], n4)
		i = n4
	} else if n >= 2 {
		n2 := n &^ 1
		ictForwardF64SSE2(&r[0], &g[0], &b[0], n2)
		i = n2
	}
	if i < n {
		ictForwardF64Generic(r[i:], g[i:], b[i:])
	}
}

// simdICTForwardF32 优先通过AVX2执行float32不可逆分量正变换，不足8元素部分回退纯Go
// 入参: r 红/亮度输出平面, g 绿/蓝差输出平面, b 蓝/红差输出平面
func simdICTForwardF32(r, g, b []float32) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = g[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		ictForwardF32AVX2(&r[0], &g[0], &b[0], n8)
		if n8 < n {
			ictForwardF32Generic(r[n8:], g[n8:], b[n8:])
		}
		return
	}
	ictForwardF32Generic(r, g, b)
}

// simdRCTInverseI64 优先通过AVX2执行int64可逆分量逆变换并校验算术范围，不足4元素部分回退纯Go
// 入参: y 亮度/红输出平面, cb 蓝差/绿输出平面, cr 红差/蓝输出平面
// 返回: bool 输入是否全部在合法算术范围内
func simdRCTInverseI64(y, cb, cr []int64) bool {
	n := len(y)
	if n == 0 {
		return true
	}
	_ = cb[n-1]
	_ = cr[n-1]
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		if !rctInverseI64AVX2(&y[0], &cb[0], &cr[0], n4) {
			return false
		}
		if n4 < n {
			return rctInverseI64Generic(y[n4:], cb[n4:], cr[n4:])
		}
		return true
	}
	return rctInverseI64Generic(y, cb, cr)
}

// simdRCTForwardI64 优先通过AVX2执行int64可逆分量正变换并校验算术范围，不足4元素部分回退纯Go
// 入参: r 红/亮度输出平面, g 绿/蓝差输出平面, b 蓝/红差输出平面
// 返回: bool 输入是否全部在合法算术范围内
func simdRCTForwardI64(r, g, b []int64) bool {
	n := len(r)
	if n == 0 {
		return true
	}
	_ = g[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		if !rctForwardI64AVX2(&r[0], &g[0], &b[0], n4) {
			return false
		}
		if n4 < n {
			return rctForwardI64Generic(r[n4:], g[n4:], b[n4:])
		}
		return true
	}
	return rctForwardI64Generic(r, g, b)
}

// simdDequantStripeF32U32Col 优先通过AVX2执行4行条带列优先32位幅度反量化写回float32，不足4列部分回退纯Go
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, commonHalf 统一中点偏移, scale 量化步长
func simdDequantStripeF32U32Col(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []float32, commonHalf, scale float64) {
	n := len(cols)
	if n == 0 {
		return
	}
	_ = mag32[n*4-1]
	_ = dst0[n-1]
	_ = dst1[n-1]
	_ = dst2[n-1]
	_ = dst3[n-1]
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		dequantStripeF32U32ColAVX2(&cols[0], &mag32[0], &dst0[0], &dst1[0], &dst2[0], &dst3[0], n4, commonHalf, scale)
		if n4 < n {
			dequantStripeF32U32ColGeneric(cols[n4:], mag32[n4*4:], dst0[n4:], dst1[n4:], dst2[n4:], dst3[n4:], commonHalf, scale)
		}
		return
	}
	dequantStripeF32U32ColGeneric(cols, mag32, dst0, dst1, dst2, dst3, commonHalf, scale)
}

// simdStoreStripeI32U32Col 优先通过AVX2执行4行条带列优先32位无损幅度写回int32，不足4列部分回退纯Go
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, midBit 统一中点位掩码
func simdStoreStripeI32U32Col(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []int32, midBit uint32) {
	n := len(cols)
	if n == 0 {
		return
	}
	_ = mag32[n*4-1]
	_ = dst0[n-1]
	_ = dst1[n-1]
	_ = dst2[n-1]
	_ = dst3[n-1]
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		storeStripeI32U32ColAVX2(&cols[0], &mag32[0], &dst0[0], &dst1[0], &dst2[0], &dst3[0], n4, midBit)
		if n4 < n {
			storeStripeI32U32ColGeneric(cols[n4:], mag32[n4*4:], dst0[n4:], dst1[n4:], dst2[n4:], dst3[n4:], midBit)
		}
		return
	}
	storeStripeI32U32ColGeneric(cols, mag32, dst0, dst1, dst2, dst3, midBit)
}

// simdDequantStripeF64U32Col 优先通过AVX2执行4行条带列优先32位幅度反量化写回float64，不足2列部分回退纯Go
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, commonHalf 统一中点偏移, scale 量化步长
func simdDequantStripeF64U32Col(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []float64, commonHalf, scale float64) {
	n := len(cols)
	if n == 0 {
		return
	}
	_ = mag32[n*4-1]
	_ = dst0[n-1]
	_ = dst1[n-1]
	_ = dst2[n-1]
	_ = dst3[n-1]
	if simdHasAVX2 && n >= 2 {
		n2 := n &^ 1
		dequantStripeF64U32ColAVX2(&cols[0], &mag32[0], &dst0[0], &dst1[0], &dst2[0], &dst3[0], n2, commonHalf, scale)
		if n2 < n {
			dequantStripeF64U32ColGeneric(cols[n2:], mag32[n2*4:], dst0[n2:], dst1[n2:], dst2[n2:], dst3[n2:], commonHalf, scale)
		}
		return
	}
	dequantStripeF64U32ColGeneric(cols, mag32, dst0, dst1, dst2, dst3, commonHalf, scale)
}

// simdDequantStripeF32U32ColSPP 优先通过AVX2按colVisMask双中点选择反量化SPP截断条带写回float32
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, visHalf 末遍已访问中点偏移, unvisHalf 末遍未访问中点偏移, scale 量化步长
func simdDequantStripeF32U32ColSPP(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []float32, visHalf, unvisHalf, scale float64) {
	n := len(cols)
	if n == 0 {
		return
	}
	_ = mag32[n*4-1]
	_ = dst0[n-1]
	_ = dst1[n-1]
	_ = dst2[n-1]
	_ = dst3[n-1]
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		dequantStripeF32U32ColSPPAVX2(&cols[0], &mag32[0], &dst0[0], &dst1[0], &dst2[0], &dst3[0], n4, visHalf, unvisHalf, scale)
		if n4 < n {
			dequantStripeF32U32ColSPPGeneric(cols[n4:], mag32[n4*4:], dst0[n4:], dst1[n4:], dst2[n4:], dst3[n4:], visHalf, unvisHalf, scale)
		}
		return
	}
	dequantStripeF32U32ColSPPGeneric(cols, mag32, dst0, dst1, dst2, dst3, visHalf, unvisHalf, scale)
}

// simdStoreStripeI32U32ColSPP 优先通过AVX2按colVisMask双中点选择将SPP截断条带无损幅度写回int32
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, visMid 末遍已访问中点位掩码, unvisMid 末遍未访问中点位掩码
func simdStoreStripeI32U32ColSPP(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []int32, visMid, unvisMid uint32) {
	n := len(cols)
	if n == 0 {
		return
	}
	_ = mag32[n*4-1]
	_ = dst0[n-1]
	_ = dst1[n-1]
	_ = dst2[n-1]
	_ = dst3[n-1]
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		storeStripeI32U32ColSPPAVX2(&cols[0], &mag32[0], &dst0[0], &dst1[0], &dst2[0], &dst3[0], n4, visMid, unvisMid)
		if n4 < n {
			storeStripeI32U32ColSPPGeneric(cols[n4:], mag32[n4*4:], dst0[n4:], dst1[n4:], dst2[n4:], dst3[n4:], visMid, unvisMid)
		}
		return
	}
	storeStripeI32U32ColSPPGeneric(cols, mag32, dst0, dst1, dst2, dst3, visMid, unvisMid)
}

// simdDequantStripeF64U32ColSPP 优先通过AVX2按colVisMask双中点选择反量化SPP截断条带写回float64
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, visHalf 末遍已访问中点偏移, unvisHalf 末遍未访问中点偏移, scale 量化步长
func simdDequantStripeF64U32ColSPP(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []float64, visHalf, unvisHalf, scale float64) {
	n := len(cols)
	if n == 0 {
		return
	}
	_ = mag32[n*4-1]
	_ = dst0[n-1]
	_ = dst1[n-1]
	_ = dst2[n-1]
	_ = dst3[n-1]
	if simdHasAVX2 && n >= 2 {
		n2 := n &^ 1
		dequantStripeF64U32ColSPPAVX2(&cols[0], &mag32[0], &dst0[0], &dst1[0], &dst2[0], &dst3[0], n2, visHalf, unvisHalf, scale)
		if n2 < n {
			dequantStripeF64U32ColSPPGeneric(cols[n2:], mag32[n2*4:], dst0[n2:], dst1[n2:], dst2[n2:], dst3[n2:], visHalf, unvisHalf, scale)
		}
		return
	}
	dequantStripeF64U32ColSPPGeneric(cols, mag32, dst0, dst1, dst2, dst3, visHalf, unvisHalf, scale)
}

// simdWaveletRows53InverseInterleaved4I32 优先通过AVX2四行转置核原地执行交错int32水平5/3逆小波变换
// 入参: data 连续4行起点, stride 行跨度, w 有效宽度, originX 横轴起点
func simdWaveletRows53InverseInterleaved4I32(data []int32, stride, w, originX int) {
	if !simdHasAVX2 || w < 10 {
		waveletRows53InverseInterleaved4Generic(data, stride, w, originX)
		return
	}
	even := originX & 1
	highCount := w - (w+1-even)/2
	var state [8]int32
	var mainPairs, srcOff int
	if even == 0 {
		for r := range 4 {
			row := data[r*stride : r*stride+w]
			h0 := row[1]
			state[r] = h0
			state[4+r] = row[0] - ((h0 + h0 + 2) >> 2)
		}
		mainPairs = highCount - 1
		srcOff = 2
	} else {
		for r := range 4 {
			row := data[r*stride : r*stride+w]
			h0, l0, h1 := row[0], row[1], row[2]
			e0 := l0 - ((h0 + h1 + 2) >> 2)
			row[0] = h0 + ((e0 + e0) >> 1)
			state[r] = h1
			state[4+r] = e0
		}
		mainPairs = highCount - 2
		srcOff = 3
	}
	vecPairs := mainPairs &^ 3
	if vecPairs > 0 {
		_ = data[3*stride+w-1]
		lift53HorizInterleaved4RowsI32AVX2(&data[srcOff], stride*4, &state[0], vecPairs)
	}
	waveletRows53InverseInterleaved4TailI32(data, stride, w, even, srcOff, mainPairs, vecPairs, &state)
}

// simdWaveletRows53Inverse4I32 优先通过AVX2对小宽4行转置、大宽8对融合核原地执行分区int32水平5/3逆小波变换
// 入参: data 连续4行起点, stride 行跨度, w 有效宽度, originX 横轴起点, loBuf 长度不小于4*lowCount的低频临时缓冲
func simdWaveletRows53Inverse4I32(data []int32, stride, w, originX int, loBuf []int32) {
	if !simdHasAVX2 || w < 10 {
		waveletRows53Inverse4Generic(data, stride, w, originX, loBuf)
		return
	}
	even := originX & 1
	lowCount := (w + 1 - even) / 2
	highCount := w - lowCount
	if w > 128 {
		loScratch := loBuf[:lowCount]
		var mainPairs, dstOff, hiOff int
		if even == 0 {
			mainPairs = highCount - 1
			dstOff = 0
			hiOff = lowCount + 1
		} else {
			mainPairs = highCount - 2
			dstOff = 1
			hiOff = lowCount + 2
		}
		vecPairs := mainPairs &^ 7
		for r := range 4 {
			row := data[r*stride : r*stride+w]
			copy(loScratch, row[:lowCount])
			var hPrev, ePrev int32
			if even == 0 {
				hPrev = row[lowCount]
				ePrev = loScratch[0] - ((hPrev + hPrev + 2) >> 2)
			} else {
				h0, h1 := row[lowCount], row[lowCount+1]
				ePrev = loScratch[0] - ((h0 + h1 + 2) >> 2)
				row[0] = h0 + ((ePrev + ePrev) >> 1)
				hPrev = h1
			}
			if vecPairs > 0 {
				ePrev = lift53HorizFused1RowI32AVX2(&row[dstOff], &row[hiOff], &loScratch[1], ePrev, vecPairs)
				hPrev = row[hiOff+vecPairs-1]
			}
			for t := vecPairs; t < mainPairs; t++ {
				l, h := loScratch[t+1], row[hiOff+t]
				e := l - ((hPrev + h + 2) >> 2)
				d := dstOff + t*2
				row[d] = ePrev
				row[d+1] = hPrev + ((ePrev + e) >> 1)
				hPrev, ePrev = h, e
			}
			if w&1 == even {
				row[w-2] = ePrev
				row[w-1] = hPrev + ((ePrev + ePrev) >> 1)
				continue
			}
			eLast := loScratch[lowCount-1] - ((hPrev + hPrev + 2) >> 2)
			row[w-3] = ePrev
			row[w-2] = hPrev + ((ePrev + eLast) >> 1)
			row[w-1] = eLast
		}
		return
	}
	for r := range 4 {
		copy(loBuf[r*lowCount:(r+1)*lowCount], data[r*stride:r*stride+lowCount])
	}
	var state [8]int32
	var mainPairs, dstOff, hiOff int
	if even == 0 {
		for r := range 4 {
			row := data[r*stride : r*stride+w]
			h0 := row[lowCount]
			state[r] = h0
			state[4+r] = loBuf[r*lowCount] - ((h0 + h0 + 2) >> 2)
		}
		mainPairs = highCount - 1
		dstOff = 0
		hiOff = lowCount + 1
	} else {
		for r := range 4 {
			row := data[r*stride : r*stride+w]
			h0, h1 := row[lowCount], row[lowCount+1]
			e0 := loBuf[r*lowCount] - ((h0 + h1 + 2) >> 2)
			row[0] = h0 + ((e0 + e0) >> 1)
			state[r] = h1
			state[4+r] = e0
		}
		mainPairs = highCount - 2
		dstOff = 1
		hiOff = lowCount + 2
	}
	vecPairs := mainPairs &^ 3
	if vecPairs > 0 {
		_ = data[3*stride+w-1]
		_ = loBuf[4*lowCount-1]
		lift53HorizSplit4RowsI32AVX2(&data[dstOff], &data[hiOff], &loBuf[1], stride*4, lowCount*4, &state[0], vecPairs)
	}
	waveletRows53Inverse4TailI32(data, stride, w, even, lowCount, dstOff, hiOff, mainPairs, vecPairs, loBuf, &state)
}

// simdWaveletRows53Forward4I32 优先通过AVX2按128列分块四行转置核原地执行交错int32水平5/3正小波变换并分区写回
// 入参: data 连续4行起点, stride 行跨度, w 有效宽度, originX 横轴起点, hiBuf 长度不小于4*highCount的高频临时缓冲
func simdWaveletRows53Forward4I32(data []int32, stride, w, originX int, hiBuf []int32) {
	if !simdHasAVX2 || w < 10 {
		waveletRows53Forward4Generic(data, stride, w, originX, hiBuf)
		return
	}
	even := originX & 1
	lowCount := (w + 1 - even) / 2
	highCount := w - lowCount
	var state [8]int32
	var mainPairs, srcOff, dstLoOff, dstHiOff int
	if even == 0 {
		for r := range 4 {
			row := data[r*stride : r*stride+w]
			s0, d0, s1 := row[0], row[1], row[2]
			d0Out := d0 - ((s0 + s1) >> 1)
			hiBuf[r*highCount] = d0Out
			row[0] = s0 + ((d0Out + d0Out + 2) >> 2)
			state[r] = s1
			state[4+r] = d0Out
		}
		mainPairs = lowCount - 2
		srcOff = 3
		dstLoOff = 1
		dstHiOff = 1
	} else {
		for r := range 4 {
			row := data[r*stride : r*stride+w]
			d0, s0 := row[0], row[1]
			d0Out := d0 - ((s0 + s0) >> 1)
			hiBuf[r*highCount] = d0Out
			state[r] = s0
			state[4+r] = d0Out
		}
		mainPairs = lowCount - 1
		srcOff = 2
		dstLoOff = 0
		dstHiOff = 1
	}
	vecPairs := mainPairs &^ 3
	if vecPairs > 0 {
		_ = data[3*stride+w-1]
		_ = hiBuf[4*highCount-1]
		var chunkSrc [4 * 128]int32
		var chunkLo [4 * 64]int32
		var chunkHi [4 * 64]int32
		for p0 := 0; p0 < vecPairs; p0 += 64 {
			cnt := min(64, vecPairs-p0)
			for r := range 4 {
				copy(chunkSrc[r*128:r*128+cnt*2], data[r*stride+srcOff+p0*2:r*stride+srcOff+(p0+cnt)*2])
			}
			lift53HorizForward4RowsI32AVX2(&chunkLo[0], &chunkHi[0], &chunkSrc[0], 128*4, 64*4, &state[0], cnt)
			for r := range 4 {
				copy(data[r*stride+dstLoOff+p0:r*stride+dstLoOff+p0+cnt], chunkLo[r*64:r*64+cnt])
				copy(hiBuf[r*highCount+dstHiOff+p0:r*highCount+dstHiOff+p0+cnt], chunkHi[r*64:r*64+cnt])
			}
		}
	}
	waveletRows53Forward4TailI32(data, stride, w, even, lowCount, highCount, srcOff, dstLoOff, dstHiOff, mainPairs, vecPairs, hiBuf, &state)
}

// simdWaveletRow97InverseF64 优先通过AVX2单趟4对融合核原地执行分区float64水平9/7逆小波变换
// 入参: row 分区行切片, scratch 长度不小于len(row)的临时缓冲, originX 横轴起点
// 返回: bool 是否已由SIMD融合核处理
func simdWaveletRow97InverseF64(row, scratch []float64, originX int) bool {
	w := len(row)
	if !simdHasAVX2 || w < 12 {
		return false
	}
	even := originX & 1
	lowCount := (w + 1 - even) / 2
	highCount := w - lowCount
	loScratch := scratch[:lowCount]
	copy(loScratch, row[:lowCount])
	var state [4]float64
	var mainPairs, dstOff, hiOff int
	if even == 0 {
		l0 := loScratch[0] * liftScale
		h0 := row[lowCount] * invLiftScale
		l1 := loScratch[1] * liftScale
		h1 := row[lowCount+1] * invLiftScale
		e10 := l0 + float64((-liftDelta)*(h0+h0))
		e11 := l1 + float64((-liftDelta)*(h0+h1))
		o10 := h0 + float64((-liftGamma)*(e10+e11))
		e20 := e10 + float64((-liftBeta)*(o10+o10))
		state = [4]float64{h1, e11, o10, e20}
		mainPairs = highCount - 2
		dstOff = 0
		hiOff = lowCount + 2
	} else {
		h0 := row[lowCount] * invLiftScale
		l0 := loScratch[0] * liftScale
		h1 := row[lowCount+1] * invLiftScale
		l1 := loScratch[1] * liftScale
		h2 := row[lowCount+2] * invLiftScale
		e10 := l0 + float64((-liftDelta)*(h0+h1))
		e11 := l1 + float64((-liftDelta)*(h1+h2))
		o10 := h0 + float64((-liftGamma)*(e10+e10))
		o11 := h1 + float64((-liftGamma)*(e10+e11))
		e20 := e10 + float64((-liftBeta)*(o10+o11))
		row[0] = o10 + float64((-liftAlpha)*(e20+e20))
		state = [4]float64{h2, e11, o11, e20}
		mainPairs = min(lowCount-2, highCount-3)
		dstOff = 1
		hiOff = lowCount + 3
	}
	vecPairs := mainPairs &^ 3
	if vecPairs > 0 {
		lift97HorizInverse1RowF64AVX2(&row[dstOff], &row[hiOff], &loScratch[2], &state[0], vecPairs)
	}
	waveletRow97InverseF64Tail(row, loScratch, even, lowCount, highCount, dstOff, hiOff, mainPairs, vecPairs, &state)
	return true
}

// simdWaveletRow97ForwardF64 优先通过AVX2单趟4对融合核原地执行交错float64水平9/7正小波变换并分区写回
// 入参: row 交错行切片, scratch 长度不小于len(row)的临时缓冲, originX 横轴起点
// 返回: bool 是否已由SIMD融合核处理
func simdWaveletRow97ForwardF64(row, scratch []float64, originX int) bool {
	w := len(row)
	if !simdHasAVX2 || w < 12 {
		return false
	}
	even := originX & 1
	lowCount := (w + 1 - even) / 2
	highCount := w - lowCount
	hiScratch := scratch[:highCount]
	var state [4]float64
	var mainPairs, srcOff, dstLoOff, dstHiOff int
	if even == 0 {
		e0, o0, e1, o1, e2 := row[0], row[1], row[2], row[3], row[4]
		o10 := o0 + float64(liftAlpha*(e0+e1))
		o11 := o1 + float64(liftAlpha*(e1+e2))
		e10 := e0 + float64(liftBeta*(o10+o10))
		e11 := e1 + float64(liftBeta*(o10+o11))
		o20 := o10 + float64(liftGamma*(e10+e11))
		e20 := e10 + float64(liftDelta*(o20+o20))
		row[0] = e20 * invLiftScale
		state = [4]float64{e2, o11, e11, o20}
		mainPairs = lowCount - 3
		srcOff = 5
		dstLoOff = 1
		dstHiOff = 0
	} else {
		o0, e0, o1, e1 := row[0], row[1], row[2], row[3]
		o10 := o0 + float64(liftAlpha*(e0+e0))
		o11 := o1 + float64(liftAlpha*(e0+e1))
		e10 := e0 + float64(liftBeta*(o10+o11))
		o20 := o10 + float64(liftGamma*(e10+e10))
		state = [4]float64{e1, o11, e10, o20}
		mainPairs = lowCount - 2
		srcOff = 4
		dstLoOff = 0
		dstHiOff = 0
	}
	vecPairs := mainPairs &^ 3
	if vecPairs > 0 {
		lift97HorizForward1RowF64AVX2(&row[dstLoOff], &hiScratch[dstHiOff], &row[srcOff], &state[0], vecPairs)
	}
	waveletRow97ForwardF64Tail(row, hiScratch, even, lowCount, highCount, srcOff, dstLoOff, dstHiOff, mainPairs, vecPairs, &state)
	return true
}

// simdWaveletRow97InverseF32 优先通过AVX2单趟8对融合核原地执行分区float32水平9/7逆小波变换
// 入参: row 分区行切片, scratch 长度不小于len(row)的临时缓冲, originX 横轴起点
// 返回: bool 是否已由SIMD融合核处理
func simdWaveletRow97InverseF32(row, scratch []float32, originX int) bool {
	w := len(row)
	if !simdHasAVX2 || w < 20 {
		return false
	}
	even := originX & 1
	lowCount := (w + 1 - even) / 2
	highCount := w - lowCount
	loScratch := scratch[:lowCount]
	copy(loScratch, row[:lowCount])
	var state [4]float32
	var mainPairs, dstOff, hiOff int
	if even == 0 {
		l0 := loScratch[0] * liftScale32
		h0 := row[lowCount] * invLiftScale32
		l1 := loScratch[1] * liftScale32
		h1 := row[lowCount+1] * invLiftScale32
		e10 := l0 + float32((-liftDelta32)*(h0+h0))
		e11 := l1 + float32((-liftDelta32)*(h0+h1))
		o10 := h0 + float32((-liftGamma32)*(e10+e11))
		e20 := e10 + float32((-liftBeta32)*(o10+o10))
		state = [4]float32{h1, e11, o10, e20}
		mainPairs = highCount - 2
		dstOff = 0
		hiOff = lowCount + 2
	} else {
		h0 := row[lowCount] * invLiftScale32
		l0 := loScratch[0] * liftScale32
		h1 := row[lowCount+1] * invLiftScale32
		l1 := loScratch[1] * liftScale32
		h2 := row[lowCount+2] * invLiftScale32
		e10 := l0 + float32((-liftDelta32)*(h0+h1))
		e11 := l1 + float32((-liftDelta32)*(h1+h2))
		o10 := h0 + float32((-liftGamma32)*(e10+e10))
		o11 := h1 + float32((-liftGamma32)*(e10+e11))
		e20 := e10 + float32((-liftBeta32)*(o10+o11))
		row[0] = o10 + float32((-liftAlpha32)*(e20+e20))
		state = [4]float32{h2, e11, o11, e20}
		mainPairs = min(lowCount-2, highCount-3)
		dstOff = 1
		hiOff = lowCount + 3
	}
	vecPairs := mainPairs &^ 7
	if vecPairs > 0 {
		lift97HorizInverse1RowF32AVX2(&row[dstOff], &row[hiOff], &loScratch[2], &state[0], vecPairs)
	}
	waveletRow97InverseF32Tail(row, loScratch, even, lowCount, highCount, dstOff, hiOff, mainPairs, vecPairs, &state)
	return true
}

// simdLift97ColInvStepF64 优先通过AVX2执行float64 9/7垂直逆变换单步融合提升
// 入参: outEven 偶输出行, outOdd 奇输出行, loSrc 未缩放低频源行, hiSrc 未缩放高频源行, state 4行状态缓冲
func simdLift97ColInvStepF64(outEven, outOdd, loSrc, hiSrc []float64, state *[4 * 64]float64) {
	n := len(outEven)
	if n == 0 {
		return
	}
	_ = outOdd[n-1]
	_ = loSrc[n-1]
	_ = hiSrc[n-1]
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		lift97ColInvStepF64AVX2(&outEven[0], &outOdd[0], &loSrc[0], &hiSrc[0], &state[0], n4)
		for i := n4; i < n; i++ {
			l0 := loSrc[i] * liftScale
			h0 := hiSrc[i] * invLiftScale
			prevH0, prevE1, prevO1, prevE2 := state[i], state[64+i], state[128+i], state[192+i]
			e1 := l0 + float64((-liftDelta)*(prevH0+h0))
			o1 := prevH0 + float64((-liftGamma)*(prevE1+e1))
			e2 := prevE1 + float64((-liftBeta)*(prevO1+o1))
			o2 := prevO1 + float64((-liftAlpha)*(prevE2+e2))
			outEven[i] = prevE2
			outOdd[i] = o2
			state[i], state[64+i], state[128+i], state[192+i] = h0, e1, o1, e2
		}
		return
	}
	lift97ColInvStepF64Generic(outEven, outOdd, loSrc, hiSrc, state)
}

// simdLift97ColFwdStepF64 优先通过AVX2执行float64 9/7垂直正变换单步融合提升与缩放
// 入参: outLo 低频输出行, outHi 高频输出行, oSrc 奇源行, eSrc 偶源行, state 4行状态缓冲
func simdLift97ColFwdStepF64(outLo, outHi, oSrc, eSrc []float64, state *[4 * 64]float64) {
	n := len(outLo)
	if n == 0 {
		return
	}
	_ = outHi[n-1]
	_ = oSrc[n-1]
	_ = eSrc[n-1]
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		lift97ColFwdStepF64AVX2(&outLo[0], &outHi[0], &oSrc[0], &eSrc[0], &state[0], n4)
		for i := n4; i < n; i++ {
			prevE0, prevO1, prevE1, prevO2 := state[i], state[64+i], state[128+i], state[192+i]
			eIn := eSrc[i]
			o1 := oSrc[i] + float64(liftAlpha*(prevE0+eIn))
			e1 := prevE0 + float64(liftBeta*(prevO1+o1))
			o2 := prevO1 + float64(liftGamma*(prevE1+e1))
			e2 := prevE1 + float64(liftDelta*(prevO2+o2))
			outLo[i] = e2 * invLiftScale
			outHi[i] = prevO2 * liftScale
			state[i], state[64+i], state[128+i], state[192+i] = eIn, o1, e1, o2
		}
		return
	}
	lift97ColFwdStepF64Generic(outLo, outHi, oSrc, eSrc, state)
}

// simdLift97ColInvStepF32 优先通过AVX2执行float32 9/7垂直逆变换单步融合提升
// 入参: outEven 偶输出行, outOdd 奇输出行, loSrc 未缩放低频源行, hiSrc 未缩放高频源行, state 4行状态缓冲
func simdLift97ColInvStepF32(outEven, outOdd, loSrc, hiSrc []float32, state *[4 * 64]float32) {
	n := len(outEven)
	if n == 0 {
		return
	}
	_ = outOdd[n-1]
	_ = loSrc[n-1]
	_ = hiSrc[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift97ColInvStepF32AVX2(&outEven[0], &outOdd[0], &loSrc[0], &hiSrc[0], &state[0], n8)
		for i := n8; i < n; i++ {
			l0 := loSrc[i] * liftScale32
			h0 := hiSrc[i] * invLiftScale32
			prevH0, prevE1, prevO1, prevE2 := state[i], state[64+i], state[128+i], state[192+i]
			e1 := l0 + float32((-liftDelta32)*(prevH0+h0))
			o1 := prevH0 + float32((-liftGamma32)*(prevE1+e1))
			e2 := prevE1 + float32((-liftBeta32)*(prevO1+o1))
			o2 := prevO1 + float32((-liftAlpha32)*(prevE2+e2))
			outEven[i] = prevE2
			outOdd[i] = o2
			state[i], state[64+i], state[128+i], state[192+i] = h0, e1, o1, e2
		}
		return
	}
	lift97ColInvStepF32Generic(outEven, outOdd, loSrc, hiSrc, state)
}

// simdLift97ColInvChunkF32 优先通过AVX2双路16列寄存器常驻核单次调用执行整条带float32 9/7垂直逆变换
// 入参: data 主平面列条带起点, stride 主平面行跨度, block 低频半缓冲, state 4行状态缓冲, dstOff 起始输出行, hiOff 起始高频行, cols 列数, steps 总步数
func simdLift97ColInvChunkF32(data []float32, stride int, block []float32, state *[4 * 64]float32, dstOff, hiOff, cols, steps int) {
	if steps <= 0 || cols <= 0 {
		return
	}
	if simdHasAVX2 && cols >= 8 {
		cols8 := cols &^ 7
		lift97ColInvChunkF32AVX2(&data[dstOff*stride], &block[2*cols], &data[hiOff*stride], &state[0], stride*4, cols*4, cols8, steps)
		if cols8 < cols {
			for t := range steps {
				r := dstOff + t*2
				outEven := data[r*stride : r*stride+cols]
				outOdd := data[(r+1)*stride : (r+1)*stride+cols]
				loRow := block[(2+t)*cols : (3+t)*cols]
				hiRow := data[(hiOff+t)*stride : (hiOff+t)*stride+cols]
				for i := cols8; i < cols; i++ {
					l0 := loRow[i] * liftScale32
					h0 := hiRow[i] * invLiftScale32
					prevH0, prevE1, prevO1, prevE2 := state[i], state[64+i], state[128+i], state[192+i]
					e1 := l0 + float32((-liftDelta32)*(prevH0+h0))
					o1 := prevH0 + float32((-liftGamma32)*(prevE1+e1))
					e2 := prevE1 + float32((-liftBeta32)*(prevO1+o1))
					o2 := prevO1 + float32((-liftAlpha32)*(prevE2+e2))
					outEven[i] = prevE2
					outOdd[i] = o2
					state[i], state[64+i], state[128+i], state[192+i] = h0, e1, o1, e2
				}
			}
		}
		return
	}
	for t := range steps {
		dRow := dstOff + t*2
		simdLift97ColInvStepF32(
			data[dRow*stride:dRow*stride+cols],
			data[(dRow+1)*stride:(dRow+1)*stride+cols],
			block[(2+t)*cols:(3+t)*cols],
			data[(hiOff+t)*stride:(hiOff+t)*stride+cols],
			state,
		)
	}
}

// simdLift97ColInvChunkF64 优先通过AVX2双路8列寄存器常驻核按16对行分块执行float64 9/7垂直逆变换
// 入参: data 主平面列条带起点, stride 主平面行跨度, block 低频半缓冲, state 4行状态缓冲, dstOff 起始输出行, hiOff 起始高频行, cols 列数, steps 总步数
func simdLift97ColInvChunkF64(data []float64, stride int, block []float64, state *[4 * 64]float64, dstOff, hiOff, cols, steps int) {
	if steps <= 0 || cols <= 0 {
		return
	}
	if simdHasAVX2 && cols >= 4 {
		cols4 := cols &^ 3
		for t0 := 0; t0 < steps; t0 += 16 {
			cnt := min(16, steps-t0)
			dRow := dstOff + t0*2
			lift97ColInvChunkF64AVX2(&data[dRow*stride], &block[(2+t0)*cols], &data[(hiOff+t0)*stride], &state[0], stride*8, cols*8, cols4, cnt)
			if cols4 < cols {
				for k := range cnt {
					r := dRow + k*2
					outEven := data[r*stride : r*stride+cols]
					outOdd := data[(r+1)*stride : (r+1)*stride+cols]
					loRow := block[(2+t0+k)*cols : (3+t0+k)*cols]
					hiRow := data[(hiOff+t0+k)*stride : (hiOff+t0+k)*stride+cols]
					for i := cols4; i < cols; i++ {
						l0 := loRow[i] * liftScale
						h0 := hiRow[i] * invLiftScale
						prevH0, prevE1, prevO1, prevE2 := state[i], state[64+i], state[128+i], state[192+i]
						e1 := l0 + float64((-liftDelta)*(prevH0+h0))
						o1 := prevH0 + float64((-liftGamma)*(prevE1+e1))
						e2 := prevE1 + float64((-liftBeta)*(prevO1+o1))
						o2 := prevO1 + float64((-liftAlpha)*(prevE2+e2))
						outEven[i] = prevE2
						outOdd[i] = o2
						state[i], state[64+i], state[128+i], state[192+i] = h0, e1, o1, e2
					}
				}
			}
		}
		return
	}
	for t := range steps {
		dRow := dstOff + t*2
		simdLift97ColInvStepF64(
			data[dRow*stride:dRow*stride+cols],
			data[(dRow+1)*stride:(dRow+1)*stride+cols],
			block[(2+t)*cols:(3+t)*cols],
			data[(hiOff+t)*stride:(hiOff+t)*stride+cols],
			state,
		)
	}
}

// simdLift97ColFwdChunkF64 优先通过AVX2双路8列寄存器常驻核按16对行分块执行float64 9/7垂直正变换
// 入参: data 主平面列条带起点, stride 主平面行跨度, block 高频半缓冲, state 4行状态缓冲, srcOff 起始源行, dstLoOff 起始低频输出行, dstHiOff 起始高频输出行, cols 列数, steps 总步数
func simdLift97ColFwdChunkF64(data []float64, stride int, block []float64, state *[4 * 64]float64, srcOff, dstLoOff, dstHiOff, cols, steps int) {
	if steps <= 0 || cols <= 0 {
		return
	}
	if simdHasAVX2 && cols >= 4 {
		cols4 := cols &^ 3
		for t0 := 0; t0 < steps; t0 += 16 {
			cnt := min(16, steps-t0)
			sRow := srcOff + t0*2
			lift97ColFwdChunkF64AVX2(&data[(dstLoOff+t0)*stride], &block[(dstHiOff+t0)*cols], &data[sRow*stride], &state[0], stride*8, cols*8, cols4, cnt)
			if cols4 < cols {
				for k := range cnt {
					sr := sRow + k*2
					outLo := data[(dstLoOff+t0+k)*stride : (dstLoOff+t0+k)*stride+cols]
					outHi := block[(dstHiOff+t0+k)*cols : (dstHiOff+t0+k+1)*cols]
					oRow := data[sr*stride : sr*stride+cols]
					eRow := data[(sr+1)*stride : (sr+1)*stride+cols]
					for i := cols4; i < cols; i++ {
						prevE0, prevO1, prevE1, prevO2 := state[i], state[64+i], state[128+i], state[192+i]
						eIn := eRow[i]
						o1 := oRow[i] + float64(liftAlpha*(prevE0+eIn))
						e1 := prevE0 + float64(liftBeta*(prevO1+o1))
						o2 := prevO1 + float64(liftGamma*(prevE1+e1))
						e2 := prevE1 + float64(liftDelta*(prevO2+o2))
						outLo[i] = e2 * invLiftScale
						outHi[i] = prevO2 * liftScale
						state[i], state[64+i], state[128+i], state[192+i] = eIn, o1, e1, o2
					}
				}
			}
		}
		return
	}
	for t := range steps {
		sRow := srcOff + t*2
		simdLift97ColFwdStepF64(
			data[(dstLoOff+t)*stride:(dstLoOff+t)*stride+cols],
			block[(dstHiOff+t)*cols:(dstHiOff+t+1)*cols],
			data[sRow*stride:sRow*stride+cols],
			data[(sRow+1)*stride:(sRow+1)*stride+cols],
			state,
		)
	}
}

// simdBswapU16 优先通过AVX2与SSE2执行uint16小端到大端字节序翻转
// 入参: dst 大端输出行, src 小端输入行
func simdBswapU16(dst, src []byte) {
	n := len(src) >> 1
	if n == 0 {
		return
	}
	_ = dst[n*2-1]
	_ = src[n*2-1]
	i := 0
	if simdHasAVX2 && n >= 16 {
		n16 := n &^ 15
		bswapU16AVX2(&dst[0], &src[0], n16)
		i = n16
	} else if n >= 8 {
		n8 := n &^ 7
		bswapU16SSE2(&dst[0], &src[0], n8)
		i = n8
	}
	if i < n {
		bswapU16Generic(dst[i*2:n*2], src[i*2:n*2])
	}
}

// simdPackRGBU16ToRGBA64Opaque 优先通过AVX2与SSE2执行16位RGB字节序翻转与不透明RGBA64打包
// 入参: dst 目标RGBA64行字节, r 红通道小端行, g 绿通道小端行, b 蓝通道小端行
func simdPackRGBU16ToRGBA64Opaque(dst, r, g, b []byte) {
	n := len(r) >> 1
	if n == 0 {
		return
	}
	_ = dst[n*8-1]
	_ = r[n*2-1]
	_ = g[n*2-1]
	_ = b[n*2-1]
	i := 0
	if simdHasAVX2 && n >= 16 {
		n16 := n &^ 15
		packRGBU16ToRGBA64OpaqueAVX2(&dst[0], &r[0], &g[0], &b[0], n16)
		i = n16
	} else if n >= 8 {
		n8 := n &^ 7
		packRGBU16ToRGBA64OpaqueSSE2(&dst[0], &r[0], &g[0], &b[0], n8)
		i = n8
	}
	if i < n {
		packRGBU16ToRGBA64OpaqueGeneric(dst[i*8:n*8], r[i*2:n*2], g[i*2:n*2], b[i*2:n*2])
	}
}

// simdPackRGBAU16ToRGBA64 优先通过AVX2与SSE2执行16位RGBA字节序翻转与RGBA64打包
// 入参: dst 目标RGBA64行字节, r 红通道小端行, g 绿通道小端行, b 蓝通道小端行, a 透明通道小端行
func simdPackRGBAU16ToRGBA64(dst, r, g, b, a []byte) {
	n := len(r) >> 1
	if n == 0 {
		return
	}
	_ = dst[n*8-1]
	_ = r[n*2-1]
	_ = g[n*2-1]
	_ = b[n*2-1]
	_ = a[n*2-1]
	i := 0
	if simdHasAVX2 && n >= 16 {
		n16 := n &^ 15
		packRGBAU16ToRGBA64AVX2(&dst[0], &r[0], &g[0], &b[0], &a[0], n16)
		i = n16
	} else if n >= 8 {
		n8 := n &^ 7
		packRGBAU16ToRGBA64SSE2(&dst[0], &r[0], &g[0], &b[0], &a[0], n8)
		i = n8
	}
	if i < n {
		packRGBAU16ToRGBA64Generic(dst[i*8:n*8], r[i*2:n*2], g[i*2:n*2], b[i*2:n*2], a[i*2:n*2])
	}
}

// simdScale12ToU16BE 优先通过AVX2与SSE2执行12位样本无损缩放为大端16位字节行
// 入参: dst 大端16位输出行, src 小端12位输入行
func simdScale12ToU16BE(dst, src []byte) {
	n := len(src) >> 1
	if n == 0 {
		return
	}
	_ = dst[n*2-1]
	_ = src[n*2-1]
	i := 0
	if simdHasAVX2 && n >= 16 {
		n16 := n &^ 15
		scale12ToU16BEAVX2(&dst[0], &src[0], n16)
		i = n16
	} else if n >= 8 {
		n8 := n &^ 7
		scale12ToU16BESSE2(&dst[0], &src[0], n8)
		i = n8
	}
	if i < n {
		scale12ToU16BEGeneric(dst[i*2:n*2], src[i*2:n*2])
	}
}

// simdPackRGB12ToRGBA64Opaque 优先通过AVX2与SSE2执行12位RGB无损缩放与不透明RGBA64打包
// 入参: dst 目标RGBA64行字节, r 红通道小端行, g 绿通道小端行, b 蓝通道小端行
func simdPackRGB12ToRGBA64Opaque(dst, r, g, b []byte) {
	n := len(r) >> 1
	if n == 0 {
		return
	}
	_ = dst[n*8-1]
	_ = r[n*2-1]
	_ = g[n*2-1]
	_ = b[n*2-1]
	i := 0
	if simdHasAVX2 && n >= 16 {
		n16 := n &^ 15
		packRGB12ToRGBA64OpaqueAVX2(&dst[0], &r[0], &g[0], &b[0], n16)
		i = n16
	} else if n >= 8 {
		n8 := n &^ 7
		packRGB12ToRGBA64OpaqueSSE2(&dst[0], &r[0], &g[0], &b[0], n8)
		i = n8
	}
	if i < n {
		packRGB12ToRGBA64OpaqueGeneric(dst[i*8:n*8], r[i*2:n*2], g[i*2:n*2], b[i*2:n*2])
	}
}

// simdPackRGBA12ToRGBA64 优先通过AVX2与SSE2执行12位RGBA无损缩放与RGBA64打包
// 入参: dst 目标RGBA64行字节, r 红通道小端行, g 绿通道小端行, b 蓝通道小端行, a 透明通道小端行
func simdPackRGBA12ToRGBA64(dst, r, g, b, a []byte) {
	n := len(r) >> 1
	if n == 0 {
		return
	}
	_ = dst[n*8-1]
	_ = r[n*2-1]
	_ = g[n*2-1]
	_ = b[n*2-1]
	_ = a[n*2-1]
	i := 0
	if simdHasAVX2 && n >= 16 {
		n16 := n &^ 15
		packRGBA12ToRGBA64AVX2(&dst[0], &r[0], &g[0], &b[0], &a[0], n16)
		i = n16
	} else if n >= 8 {
		n8 := n &^ 7
		packRGBA12ToRGBA64SSE2(&dst[0], &r[0], &g[0], &b[0], &a[0], n8)
		i = n8
	}
	if i < n {
		packRGBA12ToRGBA64Generic(dst[i*8:n*8], r[i*2:n*2], g[i*2:n*2], b[i*2:n*2], a[i*2:n*2])
	}
}

// simdICCMatrix3x3F64 优先通过AVX2与SSE2执行3x3 ICC线性矩阵float64行向量乘加
// 入参: dstR R输出, dstG G输出, dstB B输出, srcR R输入, srcG G输入, srcB B输入, mat 行优先3x3矩阵
func simdICCMatrix3x3F64(dstR, dstG, dstB, srcR, srcG, srcB []float64, mat *[9]float64) {
	n := len(srcR)
	if n == 0 {
		return
	}
	_ = dstR[n-1]
	_ = dstG[n-1]
	_ = dstB[n-1]
	_ = srcG[n-1]
	_ = srcB[n-1]
	i := 0
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		iccMatrix3x3F64AVX2(&dstR[0], &dstG[0], &dstB[0], &srcR[0], &srcG[0], &srcB[0], &mat[0], n4)
		i = n4
	} else if n >= 2 {
		n2 := n &^ 1
		iccMatrix3x3F64SSE2(&dstR[0], &dstG[0], &dstB[0], &srcR[0], &srcG[0], &srcB[0], &mat[0], n2)
		i = n2
	}
	if i < n {
		iccMatrix3x3F64Generic(dstR[i:], dstG[i:], dstB[i:], srcR[i:], srcG[i:], srcB[i:], mat)
	}
}

// simdWaveletRow97ForwardF32 优先通过AVX2单趟8对融合核原地执行交错float32水平9/7正小波变换并分区写回
// 入参: row 交错行切片, scratch 长度不小于len(row)的临时缓冲, originX 横轴起点
// 返回: bool 是否已由SIMD融合核处理
func simdWaveletRow97ForwardF32(row, scratch []float32, originX int) bool {
	w := len(row)
	if !simdHasAVX2 || w < 20 {
		return false
	}
	even := originX & 1
	lowCount := (w + 1 - even) / 2
	highCount := w - lowCount
	hiScratch := scratch[:highCount]
	var state [4]float32
	var mainPairs, srcOff, dstLoOff, dstHiOff int
	if even == 0 {
		e0, o0, e1, o1, e2 := row[0], row[1], row[2], row[3], row[4]
		o10 := o0 + float32(liftAlpha32*(e0+e1))
		o11 := o1 + float32(liftAlpha32*(e1+e2))
		e10 := e0 + float32(liftBeta32*(o10+o10))
		e11 := e1 + float32(liftBeta32*(o10+o11))
		o20 := o10 + float32(liftGamma32*(e10+e11))
		e20 := e10 + float32(liftDelta32*(o20+o20))
		row[0] = e20 * invLiftScale32
		state = [4]float32{e2, o11, e11, o20}
		mainPairs = lowCount - 3
		srcOff = 5
		dstLoOff = 1
		dstHiOff = 0
	} else {
		o0, e0, o1, e1 := row[0], row[1], row[2], row[3]
		o10 := o0 + float32(liftAlpha32*(e0+e0))
		o11 := o1 + float32(liftAlpha32*(e0+e1))
		e10 := e0 + float32(liftBeta32*(o10+o11))
		o20 := o10 + float32(liftGamma32*(e10+e10))
		state = [4]float32{e1, o11, e10, o20}
		mainPairs = lowCount - 2
		srcOff = 4
		dstLoOff = 0
		dstHiOff = 0
	}
	vecPairs := mainPairs &^ 7
	if vecPairs > 0 {
		lift97HorizForward1RowF32AVX2(&row[dstLoOff], &hiScratch[dstHiOff], &row[srcOff], &state[0], vecPairs)
	}
	waveletRow97ForwardF32Tail(row, hiScratch, even, lowCount, highCount, srcOff, dstLoOff, dstHiOff, mainPairs, vecPairs, &state)
	return true
}

// simdLift97ColFwdChunkF32 优先通过AVX2双路16列寄存器常驻核单次调用执行整条带float32 9/7垂直正变换
// 入参: data 主平面列条带起点, stride 主平面行跨度, block 高频半缓冲, state 4行状态缓冲, srcOff 起始源行, dstLoOff 起始低频输出行, dstHiOff 起始高频输出行, cols 列数, steps 总步数
func simdLift97ColFwdChunkF32(data []float32, stride int, block []float32, state *[4 * 64]float32, srcOff, dstLoOff, dstHiOff, cols, steps int) {
	if steps <= 0 || cols <= 0 {
		return
	}
	if simdHasAVX2 && cols >= 8 {
		cols8 := cols &^ 7
		lift97ColFwdChunkF32AVX2(&data[dstLoOff*stride], &block[dstHiOff*cols], &data[srcOff*stride], &state[0], stride*4, cols*4, cols8, steps)
		if cols8 < cols {
			for t := range steps {
				sr := srcOff + t*2
				outLo := data[(dstLoOff+t)*stride : (dstLoOff+t)*stride+cols]
				outHi := block[(dstHiOff+t)*cols : (dstHiOff+t+1)*cols]
				oRow := data[sr*stride : sr*stride+cols]
				eRow := data[(sr+1)*stride : (sr+1)*stride+cols]
				for i := cols8; i < cols; i++ {
					prevE0, prevO1, prevE1, prevO2 := state[i], state[64+i], state[128+i], state[192+i]
					eIn := eRow[i]
					o1 := oRow[i] + float32(liftAlpha32*(prevE0+eIn))
					e1 := prevE0 + float32(liftBeta32*(prevO1+o1))
					o2 := prevO1 + float32(liftGamma32*(prevE1+e1))
					e2 := prevE1 + float32(liftDelta32*(prevO2+o2))
					outLo[i] = e2 * invLiftScale32
					outHi[i] = prevO2 * liftScale32
					state[i], state[64+i], state[128+i], state[192+i] = eIn, o1, e1, o2
				}
			}
		}
		return
	}
	for t := range steps {
		sRow := srcOff + t*2
		lift97ColFwdStepF32Generic(
			data[(dstLoOff+t)*stride:(dstLoOff+t)*stride+cols],
			block[(dstHiOff+t)*cols:(dstHiOff+t+1)*cols],
			data[sRow*stride:sRow*stride+cols],
			data[(sRow+1)*stride:(sRow+1)*stride+cols],
			state,
		)
	}
}

// simdLoadEncodeStripeI32 优先通过AVX2将4行int32无损系数转置写入条带列优先幅度与符号列状态
// 入参: r0 第0行, r1 第1行, r2 第2行, r3 第3行, sCols 列打包状态切片, mStripe 条带列优先幅度切片, limit32 动态范围上限, needRates 是否累计初始失真
// 返回: uint32 条带幅度或掩码, float64 平方失真累加值, bool 是否写入负号位, bool 是否全部位于合法动态范围
func simdLoadEncodeStripeI32(r0, r1, r2, r3 []int32, sCols, mStripe []uint32, limit32 int32, needRates bool) (uint32, float64, bool, bool) {
	n := len(sCols)
	if n == 0 {
		return 0, 0, false, true
	}
	_ = r0[n-1]
	_ = r1[n-1]
	_ = r2[n-1]
	_ = r3[n-1]
	_ = mStripe[(n<<2)-1]
	if simdHasAVX2 && n >= 4 && limit32 > 0 {
		n4 := n &^ 3
		nr := 0
		if needRates {
			nr = 1
		}
		var res loadStripeResult
		if !loadEncodeStripeI32AVX2(&r0[0], &r1[0], &r2[0], &r3[0], &sCols[0], &mStripe[0], n4, limit32, nr, &res) {
			return 0, 0, false, false
		}
		orMag, initBase, wroteNeg := res.orMag, res.initBase, res.negOr != 0
		if n4 < n {
			tOr, tInit, tNeg, ok := loadEncodeStripeI32Generic(r0[n4:], r1[n4:], r2[n4:], r3[n4:], sCols[n4:], mStripe[n4<<2:], limit32, needRates)
			if !ok {
				return 0, 0, false, false
			}
			orMag |= tOr
			initBase += tInit
			wroteNeg = wroteNeg || tNeg
		}
		return orMag, initBase, wroteNeg, true
	}
	return loadEncodeStripeI32Generic(r0, r1, r2, r3, sCols, mStripe, limit32, needRates)
}

// simdLoadEncodeStripeF32 优先通过AVX2将4行float32子带系数量化并转置写入条带列优先幅度与符号列状态
// 入参: r0 第0行, r1 第1行, r2 第2行, r3 第3行, sCols 列打包状态切片, mStripe 条带列优先幅度切片, invScale 量化步长倒数, limitF 动态范围上限, needRates 是否累计初始失真
// 返回: uint32 条带幅度或掩码, float64 平方失真累加值, bool 是否写入负号位, bool 是否全部位于合法动态范围
func simdLoadEncodeStripeF32(r0, r1, r2, r3 []float32, sCols, mStripe []uint32, invScale, limitF float32, needRates bool) (uint32, float64, bool, bool) {
	n := len(sCols)
	if n == 0 {
		return 0, 0, false, true
	}
	_ = r0[n-1]
	_ = r1[n-1]
	_ = r2[n-1]
	_ = r3[n-1]
	_ = mStripe[(n<<2)-1]
	if simdHasAVX2 && n >= 4 && limitF > 0 {
		n4 := n &^ 3
		nr := 0
		if needRates {
			nr = 1
		}
		var res loadStripeResult
		if !loadEncodeStripeF32AVX2(&r0[0], &r1[0], &r2[0], &r3[0], &sCols[0], &mStripe[0], n4, invScale, limitF, nr, &res) {
			return 0, 0, false, false
		}
		orMag, initBase, wroteNeg := res.orMag, res.initBase, res.negOr != 0
		if n4 < n {
			tOr, tInit, tNeg, ok := loadEncodeStripeF32Generic(r0[n4:], r1[n4:], r2[n4:], r3[n4:], sCols[n4:], mStripe[n4<<2:], invScale, limitF, needRates)
			if !ok {
				return 0, 0, false, false
			}
			orMag |= tOr
			initBase += tInit
			wroteNeg = wroteNeg || tNeg
		}
		return orMag, initBase, wroteNeg, true
	}
	return loadEncodeStripeF32Generic(r0, r1, r2, r3, sCols, mStripe, invScale, limitF, needRates)
}

// simdLoadEncodeStripeF64 优先通过AVX2将4行float64子带系数精确除法量化并转置写入条带列优先幅度与符号列状态
// 入参: r0 第0行, r1 第1行, r2 第2行, r3 第3行, sCols 列打包状态切片, mStripe 条带列优先幅度切片, scale 量化步长, limitF 动态范围上限, needRates 是否累计初始失真
// 返回: uint32 条带幅度或掩码, float64 平方失真累加值, bool 是否写入负号位, bool 是否全部位于合法动态范围
func simdLoadEncodeStripeF64(r0, r1, r2, r3 []float64, sCols, mStripe []uint32, scale, limitF float64, needRates bool) (uint32, float64, bool, bool) {
	n := len(sCols)
	if n == 0 {
		return 0, 0, false, true
	}
	_ = r0[n-1]
	_ = r1[n-1]
	_ = r2[n-1]
	_ = r3[n-1]
	_ = mStripe[(n<<2)-1]
	if simdHasAVX2 && n >= 4 && scale > 0 && limitF > 0 {
		n4 := n &^ 3
		nr := 0
		if needRates {
			nr = 1
		}
		var res loadStripeResult
		if !loadEncodeStripeF64AVX2(&r0[0], &r1[0], &r2[0], &r3[0], &sCols[0], &mStripe[0], n4, scale, limitF, nr, &res) {
			return 0, 0, false, false
		}
		orMag, initBase, wroteNeg := res.orMag, res.initBase, res.negOr != 0
		if n4 < n {
			tOr, tInit, tNeg, ok := loadEncodeStripeF64Generic(r0[n4:], r1[n4:], r2[n4:], r3[n4:], sCols[n4:], mStripe[n4<<2:], scale, limitF, needRates)
			if !ok {
				return 0, 0, false, false
			}
			orMag |= tOr
			initBase += tInit
			wroteNeg = wroteNeg || tNeg
		}
		return orMag, initBase, wroteNeg, true
	}
	return loadEncodeStripeF64Generic(r0, r1, r2, r3, sCols, mStripe, scale, limitF, needRates)
}

// simdQuantizeSRGBChunk255 优先通过AVX2零分支核将线性sRGB浮点块批量精确量化为不透明RGBA像素
// 入参: dst 目标RGBA行字节, r R线性强度块, g G线性强度块, b B线性强度块
func simdQuantizeSRGBChunk255(dst []byte, r, g, b []float64) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = g[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		quantizeSRGBChunk255AVX2(&dst[0], &r[0], &g[0], &b[0], &srgb8Tables.base[0], &srgb8Tables.edge[0], n4)
		if n4 < n {
			quantizeSRGBChunk255Generic(dst[n4*4:], r[n4:], g[n4:], b[n4:])
		}
		return
	}
	quantizeSRGBChunk255Generic(dst, r, g, b)
}

// simdLift97ColInvChunkF32Rolling 优先通过AVX2双路16列寄存器常驻核单次调用执行滚动窗口float32 9/7垂直逆变换
// 入参: out 连续L1输出块, outStride 输出行跨度, loBase 低频波次输入起点, hiBase 高频波次输入起点, waveStride 波次输入行跨度, state 4行状态缓冲, cols 列数（不大于64）, steps 总步数
func simdLift97ColInvChunkF32Rolling(out []float32, outStride int, loBase, hiBase []float32, waveStride int, state *[4 * 64]float32, cols, steps int) {
	if steps <= 0 || cols <= 0 {
		return
	}
	_ = out[(steps*2-1)*outStride+cols-1]
	_ = loBase[(steps-1)*waveStride+cols-1]
	_ = hiBase[(steps-1)*waveStride+cols-1]
	if simdHasAVX2 && cols >= 8 {
		cols8 := cols &^ 7
		lift97ColInvChunkF32RollingAVX2(&out[0], &loBase[0], &hiBase[0], &state[0], outStride*4, waveStride*4, cols8, steps)
		if cols8 < cols {
			for t := range steps {
				r := t * 2
				outEven := out[r*outStride : r*outStride+cols]
				outOdd := out[(r+1)*outStride : (r+1)*outStride+cols]
				loRow := loBase[t*waveStride : t*waveStride+cols]
				hiRow := hiBase[t*waveStride : t*waveStride+cols]
				for i := cols8; i < cols; i++ {
					l0 := loRow[i] * liftScale32
					h0 := hiRow[i] * invLiftScale32
					prevH0, prevE1, prevO1, prevE2 := state[i], state[64+i], state[128+i], state[192+i]
					e1 := l0 + float32((-liftDelta32)*(prevH0+h0))
					o1 := prevH0 + float32((-liftGamma32)*(prevE1+e1))
					e2 := prevE1 + float32((-liftBeta32)*(prevO1+o1))
					o2 := prevO1 + float32((-liftAlpha32)*(prevE2+e2))
					outEven[i] = prevE2
					outOdd[i] = o2
					state[i], state[64+i], state[128+i], state[192+i] = h0, e1, o1, e2
				}
			}
		}
		return
	}
	for t := range steps {
		r := t * 2
		lift97ColInvStepF32Generic(
			out[r*outStride:r*outStride+cols],
			out[(r+1)*outStride:(r+1)*outStride+cols],
			loBase[t*waveStride:t*waveStride+cols],
			hiBase[t*waveStride:t*waveStride+cols],
			state,
		)
	}
}
