// Copyright 2026 肖其顿 (XIAO QI DUN)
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

// collectSigNegU16AVX2 使用AVX2扫描最多256个状态字并收集显著样本下标与符号位
//
//go:noescape
func collectSigNegU16AVX2(states *uint16, n int, out *uint16) int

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

// lift53HorizInterleaved4RowsI32AVX2 使用AVX2对4行交错int32样本执行4对对齐的水平5/3融合逆变换
//
//go:noescape
func lift53HorizInterleaved4RowsI32AVX2(src *int32, strideBytes int, state *int32, count int)

// lift53HorizSplit4RowsI32AVX2 使用AVX2对4行分区int32样本执行4对对齐的水平5/3融合逆变换
//
//go:noescape
func lift53HorizSplit4RowsI32AVX2(dst, hi, lo *int32, strideBytes, loStrideBytes int, state *int32, count int)

// simdLift53InvPredictRowI32 优先通过AVX2执行单行5/3垂直逆变换偶位预测，不足8元素部分回退纯Go
// 入参: dst 目标偶位行, a 上相邻奇位行, b 下相邻奇位行
func simdLift53InvPredictRowI32(dst, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift53InvPredictI32AVX2(&dst[0], &a[0], &b[0], n8)
		if n8 < n {
			lift53InvPredictRowGeneric(dst[n8:], a[n8:], b[n8:])
		}
		return
	}
	lift53InvPredictRowGeneric(dst, a, b)
}

// simdLift53InvUpdateRowI32 优先通过AVX2执行单行5/3垂直逆变换奇位更新，不足8元素部分回退纯Go
// 入参: dst 目标奇位行, a 上相邻偶位行, b 下相邻偶位行
func simdLift53InvUpdateRowI32(dst, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift53InvUpdateI32AVX2(&dst[0], &a[0], &b[0], n8)
		if n8 < n {
			lift53InvUpdateRowGeneric(dst[n8:], a[n8:], b[n8:])
		}
		return
	}
	lift53InvUpdateRowGeneric(dst, a, b)
}

// simdLift53FwdUpdateRowI32 优先通过AVX2执行单行5/3垂直正变换偶位更新，不足8元素部分回退纯Go
// 入参: dst 目标偶位行, a 上相邻奇位行, b 下相邻奇位行
func simdLift53FwdUpdateRowI32(dst, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift53FwdUpdateI32AVX2(&dst[0], &a[0], &b[0], n8)
		if n8 < n {
			lift53FwdUpdateRowGeneric(dst[n8:], a[n8:], b[n8:])
		}
		return
	}
	lift53FwdUpdateRowGeneric(dst, a, b)
}

// simdLift53InvPredictOutRowI32 优先通过AVX2执行单行5/3逆变换偶位预测异地写出，不足8元素部分回退纯Go
// 入参: dst 目标输出行, src 源偶位行, a 上相邻奇位行, b 下相邻奇位行
func simdLift53InvPredictOutRowI32(dst, src, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift53InvPredictOutI32AVX2(&dst[0], &src[0], &a[0], &b[0], n8)
		if n8 < n {
			lift53InvPredictOutRowGeneric(dst[n8:], src[n8:], a[n8:], b[n8:])
		}
		return
	}
	lift53InvPredictOutRowGeneric(dst, src, a, b)
}

// simdLift53InvUpdateOutRowI32 优先通过AVX2执行单行5/3逆变换奇位更新异地写出，不足8元素部分回退纯Go
// 入参: dst 目标输出行, src 源奇位行, a 上相邻偶位行, b 下相邻偶位行
func simdLift53InvUpdateOutRowI32(dst, src, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift53InvUpdateOutI32AVX2(&dst[0], &src[0], &a[0], &b[0], n8)
		if n8 < n {
			lift53InvUpdateOutRowGeneric(dst[n8:], src[n8:], a[n8:], b[n8:])
		}
		return
	}
	lift53InvUpdateOutRowGeneric(dst, src, a, b)
}

// simdLift53FwdPredictOutRowI32 优先通过AVX2执行单行5/3正变换奇位预测异地写出，不足8元素部分回退纯Go
// 入参: dst 目标输出行, src 源奇位行, a 上相邻偶位行, b 下相邻偶位行
func simdLift53FwdPredictOutRowI32(dst, src, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift53FwdPredictOutI32AVX2(&dst[0], &src[0], &a[0], &b[0], n8)
		if n8 < n {
			lift53FwdPredictOutRowGeneric(dst[n8:], src[n8:], a[n8:], b[n8:])
		}
		return
	}
	lift53FwdPredictOutRowGeneric(dst, src, a, b)
}

// simdLift53FwdUpdateOutRowI32 优先通过AVX2执行单行5/3正变换偶位更新异地写出，不足8元素部分回退纯Go
// 入参: dst 目标输出行, src 源偶位行, a 上相邻奇位行, b 下相邻奇位行
func simdLift53FwdUpdateOutRowI32(dst, src, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift53FwdUpdateOutI32AVX2(&dst[0], &src[0], &a[0], &b[0], n8)
		if n8 < n {
			lift53FwdUpdateOutRowGeneric(dst[n8:], src[n8:], a[n8:], b[n8:])
		}
		return
	}
	lift53FwdUpdateOutRowGeneric(dst, src, a, b)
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

// simdScaleCopyRowF32 优先通过AVX2执行float32整行缩放复制，不足8元素部分回退纯Go
// 入参: dst 目标行, src 源行, factor 缩放系数
func simdScaleCopyRowF32(dst, src []float32, factor float32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		scaleCopyF32AVX2(&dst[0], &src[0], n8, factor)
		if n8 < n {
			scaleCopyRowF32Generic(dst[n8:], src[n8:], factor)
		}
		return
	}
	scaleCopyRowF32Generic(dst, src, factor)
}

// simdLift97RowF32 优先通过AVX2执行单行float32 9/7垂直提升，不足8元素部分回退纯Go
// 入参: dst 目标行, a 上相邻行, b 下相邻行, factor 提升系数
func simdLift97RowF32(dst, a, b []float32, factor float32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift97F32AVX2(&dst[0], &a[0], &b[0], n8, factor)
		if n8 < n {
			lift97RowF32Generic(dst[n8:], a[n8:], b[n8:], factor)
		}
		return
	}
	lift97RowF32Generic(dst, a, b, factor)
}

// simdLift97OutRowF32 优先通过AVX2执行单行float32 9/7提升并异地写出，不足8元素部分回退纯Go
// 入参: dst 目标输出行, src 源行, a 上相邻行, b 下相邻行, factor 提升系数
func simdLift97OutRowF32(dst, src, a, b []float32, factor float32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift97OutF32AVX2(&dst[0], &src[0], &a[0], &b[0], n8, factor)
		if n8 < n {
			lift97OutRowF32Generic(dst[n8:], src[n8:], a[n8:], b[n8:], factor)
		}
		return
	}
	lift97OutRowF32Generic(dst, src, a, b, factor)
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

// simdScaleCopyRowF64 优先通过AVX2执行float64整行缩放复制，不足4元素部分回退纯Go
// 入参: dst 目标行, src 源行, factor 缩放系数
func simdScaleCopyRowF64(dst, src []float64, factor float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		scaleCopyF64AVX2(&dst[0], &src[0], n4, factor)
		if n4 < n {
			scaleCopyRowF64Generic(dst[n4:], src[n4:], factor)
		}
		return
	}
	scaleCopyRowF64Generic(dst, src, factor)
}

// simdLift97RowF64 优先通过AVX2执行单行float64 9/7垂直提升，不足4元素部分回退纯Go
// 入参: dst 目标行, a 上相邻行, b 下相邻行, factor 提升系数
func simdLift97RowF64(dst, a, b []float64, factor float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		lift97F64AVX2(&dst[0], &a[0], &b[0], n4, factor)
		if n4 < n {
			lift97RowF64Generic(dst[n4:], a[n4:], b[n4:], factor)
		}
		return
	}
	lift97RowF64Generic(dst, a, b, factor)
}

// simdLift97OutRowF64 优先通过AVX2执行单行float64 9/7提升并异地写出，不足4元素部分回退纯Go
// 入参: dst 目标输出行, src 源行, a 上相邻行, b 下相邻行, factor 提升系数
func simdLift97OutRowF64(dst, src, a, b []float64, factor float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		lift97OutF64AVX2(&dst[0], &src[0], &a[0], &b[0], n4, factor)
		if n4 < n {
			lift97OutRowF64Generic(dst[n4:], src[n4:], a[n4:], b[n4:], factor)
		}
		return
	}
	lift97OutRowF64Generic(dst, src, a, b, factor)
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

// simdRCTInverseI32 优先通过AVX2执行int32可逆分量逆变换，不足8元素部分回退纯Go
// 入参: y 亮度/红输出平面, cb 蓝差/绿输出平面, cr 红差/蓝输出平面
func simdRCTInverseI32(y, cb, cr []int32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = cb[n-1]
	_ = cr[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		rctInverseI32AVX2(&y[0], &cb[0], &cr[0], n8)
		if n8 < n {
			rctInverseI32Generic(y[n8:], cb[n8:], cr[n8:])
		}
		return
	}
	rctInverseI32Generic(y, cb, cr)
}

// simdRCTForwardI32 优先通过AVX2执行int32可逆分量正变换，不足8元素部分回退纯Go
// 入参: r 红/亮度输出平面, g 绿/蓝差输出平面, b 蓝/红差输出平面
func simdRCTForwardI32(r, g, b []int32) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = g[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		rctForwardI32AVX2(&r[0], &g[0], &b[0], n8)
		if n8 < n {
			rctForwardI32Generic(r[n8:], g[n8:], b[n8:])
		}
		return
	}
	rctForwardI32Generic(r, g, b)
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

// simdICTInverseF32 优先通过AVX2执行float32不可逆分量逆变换，不足8元素部分回退纯Go
// 入参: y 亮度/红输出平面, cb 蓝差/绿输出平面, cr 红差/蓝输出平面
func simdICTInverseF32(y, cb, cr []float32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = cb[n-1]
	_ = cr[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		ictInverseF32AVX2(&y[0], &cb[0], &cr[0], n8)
		if n8 < n {
			ictInverseF32Generic(y[n8:], cb[n8:], cr[n8:])
		}
		return
	}
	ictInverseF32Generic(y, cb, cr)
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

// simdPackRGBU8ToRGBAOpaque 优先通过AVX2将8位三分量字节行打包写入不透明RGBA行
// 入参: dst 目标RGBA行字节, r 红通道行, g 绿通道行, b 蓝通道行
func simdPackRGBU8ToRGBAOpaque(dst, r, g, b []byte) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = g[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 16 {
		n16 := n &^ 15
		packRGBU8ToRGBAOpaqueAVX2(&dst[0], &r[0], &g[0], &b[0], n16)
		if n16 < n {
			packRGBU8ToRGBAOpaqueGeneric(dst[n16*4:], r[n16:], g[n16:], b[n16:])
		}
		return
	}
	packRGBU8ToRGBAOpaqueGeneric(dst, r, g, b)
}

// simdPackRGBAU8ToRGBA 优先通过AVX2将8位四分量字节行打包写入RGBA行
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
	if simdHasAVX2 && n >= 16 {
		n16 := n &^ 15
		packRGBAU8ToRGBAAVX2(&dst[0], &r[0], &g[0], &b[0], &a[0], n16)
		if n16 < n {
			packRGBAU8ToRGBAGeneric(dst[n16*4:], r[n16:], g[n16:], b[n16:], a[n16:])
		}
		return
	}
	packRGBAU8ToRGBAGeneric(dst, r, g, b, a)
}

// simdCollectSigNegU16 优先通过AVX2扫描最多256个状态字并收集显著样本下标与符号位
// 入参: states 条带状态字切片, out 目标打包输出切片
// 返回: int 收集到的显著样本数
func simdCollectSigNegU16(states, out []uint16) int {
	n := len(states)
	if n == 0 {
		return 0
	}
	_ = out[n-1]
	if simdHasAVX2 && n >= 16 {
		return collectSigNegU16AVX2(&states[0], n, &out[0])
	}
	return collectSigNegU16Generic(states, out)
}

// simdICTInverseF64 优先通过AVX2执行float64不可逆分量逆变换，不足4元素部分回退纯Go
// 入参: y 亮度/红输出平面, cb 蓝差/绿输出平面, cr 红差/蓝输出平面
func simdICTInverseF64(y, cb, cr []float64) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = cb[n-1]
	_ = cr[n-1]
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		ictInverseF64AVX2(&y[0], &cb[0], &cr[0], n4)
		if n4 < n {
			ictInverseF64Generic(y[n4:], cb[n4:], cr[n4:])
		}
		return
	}
	ictInverseF64Generic(y, cb, cr)
}

// simdICTForwardF64 优先通过AVX2执行float64不可逆分量正变换，不足4元素部分回退纯Go
// 入参: r 红/亮度输出平面, g 绿/蓝差输出平面, b 蓝/红差输出平面
func simdICTForwardF64(r, g, b []float64) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = g[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 4 {
		n4 := n &^ 3
		ictForwardF64AVX2(&r[0], &g[0], &b[0], n4)
		if n4 < n {
			ictForwardF64Generic(r[n4:], g[n4:], b[n4:])
		}
		return
	}
	ictForwardF64Generic(r, g, b)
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

// simdWaveletRows53Inverse4I32 优先通过AVX2四行转置核原地执行分区int32水平5/3逆小波变换
// 入参: data 连续4行起点, stride 行跨度, w 有效宽度, originX 横轴起点, loBuf 长度不小于4*lowCount的低频临时缓冲
func simdWaveletRows53Inverse4I32(data []int32, stride, w, originX int, loBuf []int32) {
	if !simdHasAVX2 || w < 10 {
		waveletRows53Inverse4Generic(data, stride, w, originX, loBuf)
		return
	}
	even := originX & 1
	lowCount := (w + 1 - even) / 2
	highCount := w - lowCount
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
