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

package j2kgo

import (
	"encoding/binary"
	"math"
	"math/bits"
)

// 9/7 float32与ICT及8位sYCC定点Q16转换常量
const (
	liftAlpha32    float32 = -1.586134342059924
	liftBeta32     float32 = -0.052980118572961
	liftGamma32    float32 = 0.882911075530934
	liftDelta32    float32 = 0.443506852043971
	liftScale32    float32 = 1.230174104914001
	invLiftScale32 float32 = 1.0 / liftScale32
	ictCrR32       float32 = 1.402
	ictCbG32       float32 = 0.34413
	ictCrG32       float32 = 0.71414
	ictCbB32       float32 = 1.772
	ictCrR64       float64 = 1.402
	ictCbG64       float64 = 0.34413
	ictCrG64       float64 = 0.71414
	ictCbB64       float64 = 1.772
	ictFwdYR64     float64 = 0.299
	ictFwdYG64     float64 = 0.587
	ictFwdYB64     float64 = 0.114
	ictFwdCbR64    float64 = -0.16875
	ictFwdCbG64    float64 = 0.33126
	ictFwdCbB64    float64 = 0.5
	ictFwdCrR64    float64 = 0.5
	ictFwdCrG64    float64 = 0.41869
	ictFwdCrB64    float64 = 0.08131
	ictFwdYR32     float32 = 0.299
	ictFwdYG32     float32 = 0.587
	ictFwdYB32     float32 = 0.114
	ictFwdCbR32    float32 = -0.16875
	ictFwdCbG32    float32 = 0.33126
	ictFwdCbB32    float32 = 0.5
	ictFwdCrR32    float32 = 0.5
	ictFwdCrG32    float32 = 0.41869
	ictFwdCrB32    float32 = 0.08131
	rctI64Range    int64   = 1 << 60
	syccQ16CrR     int32   = 91881
	syccQ16CbG     int32   = -22553
	syccQ16CrG     int32   = -46802
	syccQ16CbB     int32   = 116130
	syccQ16Half    int32   = 32768
)

// w97InvF64Consts、w97FwdF64Consts、w97InvF32Consts与w97FwdF32Consts保存9/7融合SIMD核的精确常量表
var (
	w97InvF64Consts = [6]float64{liftScale, invLiftScale, -liftDelta, -liftGamma, -liftBeta, -liftAlpha}
	w97FwdF64Consts = [6]float64{invLiftScale, liftScale, liftAlpha, liftBeta, liftGamma, liftDelta}
	w97InvF32Consts = [6]float32{liftScale32, invLiftScale32, -liftDelta32, -liftGamma32, -liftBeta32, -liftAlpha32}
	w97FwdF32Consts = [6]float32{invLiftScale32, liftScale32, liftAlpha32, liftBeta32, liftGamma32, liftDelta32}
	w97InvF32Vec    = [48]float32{
		liftScale32, liftScale32, liftScale32, liftScale32, liftScale32, liftScale32, liftScale32, liftScale32,
		invLiftScale32, invLiftScale32, invLiftScale32, invLiftScale32, invLiftScale32, invLiftScale32, invLiftScale32, invLiftScale32,
		-liftDelta32, -liftDelta32, -liftDelta32, -liftDelta32, -liftDelta32, -liftDelta32, -liftDelta32, -liftDelta32,
		-liftGamma32, -liftGamma32, -liftGamma32, -liftGamma32, -liftGamma32, -liftGamma32, -liftGamma32, -liftGamma32,
		-liftBeta32, -liftBeta32, -liftBeta32, -liftBeta32, -liftBeta32, -liftBeta32, -liftBeta32, -liftBeta32,
		-liftAlpha32, -liftAlpha32, -liftAlpha32, -liftAlpha32, -liftAlpha32, -liftAlpha32, -liftAlpha32, -liftAlpha32,
	}
	w97FwdF32Vec = [48]float32{
		invLiftScale32, invLiftScale32, invLiftScale32, invLiftScale32, invLiftScale32, invLiftScale32, invLiftScale32, invLiftScale32,
		liftScale32, liftScale32, liftScale32, liftScale32, liftScale32, liftScale32, liftScale32, liftScale32,
		liftAlpha32, liftAlpha32, liftAlpha32, liftAlpha32, liftAlpha32, liftAlpha32, liftAlpha32, liftAlpha32,
		liftBeta32, liftBeta32, liftBeta32, liftBeta32, liftBeta32, liftBeta32, liftBeta32, liftBeta32,
		liftGamma32, liftGamma32, liftGamma32, liftGamma32, liftGamma32, liftGamma32, liftGamma32, liftGamma32,
		liftDelta32, liftDelta32, liftDelta32, liftDelta32, liftDelta32, liftDelta32, liftDelta32, liftDelta32,
	}
	ictFwdF32Consts = [8]float32{ictFwdYR32, ictFwdYG32, ictFwdYB32, ictFwdCbR32, ictFwdCbG32, ictFwdCbB32, ictFwdCrG32, ictFwdCrB32}
)

// loadStripeResult 保存向量化码块4行条带加载的幅度或掩码、符号写脏标志与平方失真累加值
type loadStripeResult struct {
	orMag    uint32
	negOr    uint32
	initBase float64
}

// lift53InvPredictRowGeneric 纯Go执行单行5/3垂直逆变换偶位预测步骤
// 入参: dst 目标偶位行, a 上相邻奇位行, b 下相邻奇位行
func lift53InvPredictRowGeneric(dst, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = b[n-1]
	for i := range n {
		dst[i] -= (a[i] + b[i] + 2) >> 2
	}
}

// lift53InvUpdateRowGeneric 纯Go执行单行5/3垂直逆变换奇位更新步骤
// 入参: dst 目标奇位行, a 上相邻偶位行, b 下相邻偶位行
func lift53InvUpdateRowGeneric(dst, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = b[n-1]
	for i := range n {
		dst[i] += (a[i] + b[i]) >> 1
	}
}

// lift53FwdUpdateRowGeneric 纯Go执行单行5/3垂直正变换偶位更新步骤
// 入参: dst 目标偶位行, a 上相邻奇位行, b 下相邻奇位行
func lift53FwdUpdateRowGeneric(dst, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = b[n-1]
	for i := range n {
		dst[i] += (a[i] + b[i] + 2) >> 2
	}
}

// lift53InvPredictOutRowGeneric 纯Go执行单行5/3逆变换偶位预测并异地写出
// 入参: dst 目标输出行, src 源偶位行, a 上相邻奇位行, b 下相邻奇位行
func lift53InvPredictOutRowGeneric(dst, src, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	for i := range n {
		dst[i] = src[i] - ((a[i] + b[i] + 2) >> 2)
	}
}

// lift53InvUpdateOutRowGeneric 纯Go执行单行5/3逆变换奇位更新并异地写出
// 入参: dst 目标输出行, src 源奇位行, a 上相邻偶位行, b 下相邻偶位行
func lift53InvUpdateOutRowGeneric(dst, src, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	for i := range n {
		dst[i] = src[i] + ((a[i] + b[i]) >> 1)
	}
}

// lift53FwdPredictOutRowGeneric 纯Go执行单行5/3正变换奇位预测并异地写出
// 入参: dst 目标输出行, src 源奇位行, a 上相邻偶位行, b 下相邻偶位行
func lift53FwdPredictOutRowGeneric(dst, src, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	for i := range n {
		dst[i] = src[i] - ((a[i] + b[i]) >> 1)
	}
}

// lift53FwdUpdateOutRowGeneric 纯Go执行单行5/3正变换偶位更新并异地写出
// 入参: dst 目标输出行, src 源偶位行, a 上相邻奇位行, b 下相邻奇位行
func lift53FwdUpdateOutRowGeneric(dst, src, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	for i := range n {
		dst[i] = src[i] + ((a[i] + b[i] + 2) >> 2)
	}
}

// lift53InvUpdateInterleaveGeneric 纯Go执行5/3水平逆变换奇位更新并交错写回
// 入参: dst 交错目标行, hi 高频输入, loA 左侧低频, loB 右侧低频, hiFirst 高频是否位于偶位
func lift53InvUpdateInterleaveGeneric(dst, hi, loA, loB []int32, hiFirst bool) {
	n := len(hi)
	if n == 0 {
		return
	}
	_ = dst[n*2-1]
	_ = loA[n-1]
	_ = loB[n-1]
	if !hiFirst {
		for i := range n {
			la := loA[i]
			h := hi[i] + ((la + loB[i]) >> 1)
			dst[2*i] = la
			dst[2*i+1] = h
		}
		return
	}
	for i := range n {
		lb := loB[i]
		h := hi[i] + ((loA[i] + lb) >> 1)
		dst[2*i] = h
		dst[2*i+1] = lb
	}
}

// deinterleaveI32Generic 纯Go将交错int32行拆分为偶位与奇位切片
// 入参: evenDst 偶位输出, oddDst 奇位输出, src 交错输入
func deinterleaveI32Generic(evenDst, oddDst, src []int32) {
	n := len(evenDst)
	if n == 0 {
		return
	}
	_ = oddDst[n-1]
	_ = src[n*2-1]
	for i := range n {
		evenDst[i] = src[2*i]
		oddDst[i] = src[2*i+1]
	}
}

// scaleCopyRowF32Generic 纯Go执行float32整行缩放复制
// 入参: dst 目标行, src 源行, factor 缩放系数
func scaleCopyRowF32Generic(dst, src []float32, factor float32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	for i := range n {
		dst[i] = src[i] * factor
	}
}

// lift97RowF32Generic 纯Go执行单行float32 9/7垂直提升步骤，显式禁止FMA保证跨架构逐位一致
// 入参: dst 目标行, a 上相邻行, b 下相邻行, factor 提升系数
func lift97RowF32Generic(dst, a, b []float32, factor float32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = b[n-1]
	for i := range n {
		dst[i] = dst[i] + float32(factor*(a[i]+b[i]))
	}
}

// lift97OutRowF32Generic 纯Go执行单行float32 9/7提升并异地写出，显式禁止FMA保证跨架构逐位一致
// 入参: dst 目标输出行, src 源行, a 上相邻行, b 下相邻行, factor 提升系数
func lift97OutRowF32Generic(dst, src, a, b []float32, factor float32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	for i := range n {
		dst[i] = src[i] + float32(factor*(a[i]+b[i]))
	}
}

// lift97InterleaveF32Generic 纯Go执行float32 9/7末步提升并交错写回，显式禁止FMA
// 入参: dst 交错目标行, hi 高频输入, loA 左侧低频, loB 右侧低频, factor 提升系数, hiFirst 高频是否位于偶位
func lift97InterleaveF32Generic(dst, hi, loA, loB []float32, factor float32, hiFirst bool) {
	n := len(hi)
	if n == 0 {
		return
	}
	_ = dst[n*2-1]
	_ = loA[n-1]
	_ = loB[n-1]
	if !hiFirst {
		for i := range n {
			la := loA[i]
			h := hi[i] + float32(factor*(la+loB[i]))
			dst[2*i] = la
			dst[2*i+1] = h
		}
		return
	}
	for i := range n {
		lb := loB[i]
		h := hi[i] + float32(factor*(loA[i]+lb))
		dst[2*i] = h
		dst[2*i+1] = lb
	}
}

// deinterleaveScaleF32Generic 纯Go单遍解交错并缩放float32行
// 入参: evenDst 偶位输出, oddDst 奇位输出, src 交错输入, evenScale 偶位系数, oddScale 奇位系数
func deinterleaveScaleF32Generic(evenDst, oddDst, src []float32, evenScale, oddScale float32) {
	n := len(evenDst)
	if n == 0 {
		return
	}
	_ = oddDst[n-1]
	_ = src[n*2-1]
	for i := range n {
		evenDst[i] = src[2*i] * evenScale
		oddDst[i] = src[2*i+1] * oddScale
	}
}

// scaleCopyRowF64Generic 纯Go执行float64整行缩放复制
// 入参: dst 目标行, src 源行, factor 缩放系数
func scaleCopyRowF64Generic(dst, src []float64, factor float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	for i := range n {
		dst[i] = src[i] * factor
	}
}

// lift97RowF64Generic 纯Go执行单行float64 9/7垂直提升步骤，显式禁止FMA保证跨架构逐位一致
// 入参: dst 目标行, a 上相邻行, b 下相邻行, factor 提升系数
func lift97RowF64Generic(dst, a, b []float64, factor float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = b[n-1]
	for i := range n {
		dst[i] = dst[i] + float64(factor*(a[i]+b[i]))
	}
}

// lift97OutRowF64Generic 纯Go执行单行float64 9/7提升并异地写出，显式禁止FMA保证跨架构逐位一致
// 入参: dst 目标输出行, src 源行, a 上相邻行, b 下相邻行, factor 提升系数
func lift97OutRowF64Generic(dst, src, a, b []float64, factor float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	_ = a[n-1]
	_ = b[n-1]
	for i := range n {
		dst[i] = src[i] + float64(factor*(a[i]+b[i]))
	}
}

// lift97InterleaveF64Generic 纯Go执行float64 9/7末步提升并交错写回，显式禁止FMA
// 入参: dst 交错目标行, hi 高频输入, loA 左侧低频, loB 右侧低频, factor 提升系数, hiFirst 高频是否位于偶位
func lift97InterleaveF64Generic(dst, hi, loA, loB []float64, factor float64, hiFirst bool) {
	n := len(hi)
	if n == 0 {
		return
	}
	_ = dst[n*2-1]
	_ = loA[n-1]
	_ = loB[n-1]
	if !hiFirst {
		for i := range n {
			la := loA[i]
			h := hi[i] + float64(factor*(la+loB[i]))
			dst[2*i] = la
			dst[2*i+1] = h
		}
		return
	}
	for i := range n {
		lb := loB[i]
		h := hi[i] + float64(factor*(loA[i]+lb))
		dst[2*i] = h
		dst[2*i+1] = lb
	}
}

// deinterleaveScaleF64Generic 纯Go单遍解交错并缩放float64行
// 入参: evenDst 偶位输出, oddDst 奇位输出, src 交错输入, evenScale 偶位系数, oddScale 奇位系数
func deinterleaveScaleF64Generic(evenDst, oddDst, src []float64, evenScale, oddScale float64) {
	n := len(evenDst)
	if n == 0 {
		return
	}
	_ = oddDst[n-1]
	_ = src[n*2-1]
	for i := range n {
		evenDst[i] = src[2*i] * evenScale
		oddDst[i] = src[2*i+1] * oddScale
	}
}

// deinterleaveF64Generic 纯Go将交错float64行拆分为偶位与奇位切片
// 入参: evenDst 偶位输出, oddDst 奇位输出, src 交错输入
func deinterleaveF64Generic(evenDst, oddDst, src []float64) {
	n := len(evenDst)
	if n == 0 {
		return
	}
	_ = oddDst[n-1]
	_ = src[n*2-1]
	for i := range n {
		evenDst[i] = src[2*i]
		oddDst[i] = src[2*i+1]
	}
}

// rctInverseI32Generic 纯Go执行int32可逆分量逆变换
// 入参: y 亮度/红输出平面, cb 蓝差/绿输出平面, cr 红差/蓝输出平面
func rctInverseI32Generic(y, cb, cr []int32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = cb[n-1]
	_ = cr[n-1]
	for i := range n {
		a, b, c := y[i], cb[i], cr[i]
		g := a - ((b + c) >> 2)
		y[i], cb[i], cr[i] = c+g, g, b+g
	}
}

// rctForwardI32Generic 纯Go执行int32可逆分量正变换
// 入参: r 红/亮度输出平面, g 绿/蓝差输出平面, b 蓝/红差输出平面
func rctForwardI32Generic(r, g, b []int32) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = g[n-1]
	_ = b[n-1]
	for i := range n {
		rv, gv, bv := r[i], g[i], b[i]
		r[i], g[i], b[i] = (rv+2*gv+bv)>>2, bv-gv, rv-gv
	}
}

// storeComponentI32ToU8Generic 纯Go将int32样本裁剪偏移后写入8位分量行
// 入参: dst 目标字节行, src 源int32行, lo 裁剪下界, hi 裁剪上界, off 直流偏移
func storeComponentI32ToU8Generic(dst []byte, src []int32, lo, hi, off int32) {
	n := len(src)
	if n == 0 {
		return
	}
	_ = dst[n-1]
	for i, v := range src {
		if v < lo {
			v = lo
		} else if v > hi {
			v = hi
		}
		dst[i] = byte(v + off)
	}
}

// storeComponentI32ToU16Generic 纯Go将int32样本裁剪偏移后按小端写入16位分量行
// 入参: dst 目标字节行, src 源int32行, lo 裁剪下界, hi 裁剪上界, off 直流偏移
func storeComponentI32ToU16Generic(dst []byte, src []int32, lo, hi, off int32) {
	n := len(src)
	if n == 0 {
		return
	}
	_ = dst[n*2-1]
	for i, v := range src {
		if v < lo {
			v = lo
		} else if v > hi {
			v = hi
		}
		binary.LittleEndian.PutUint16(dst[i*2:], uint16(v+off))
	}
}

// storeComponentF32ToU8Generic 纯Go将float32样本偏移裁剪并按+0.5舍入写入8位分量行
// 入参: dst 目标字节行, src 源float32行, fLo 裁剪下界, fHi 裁剪上界, fOff 直流偏移, fBias 非负平移量, bias32 整数回移量
func storeComponentF32ToU8Generic(dst []byte, src []float32, fLo, fHi, fOff, fBias float32, bias32 int32) {
	n := len(src)
	if n == 0 {
		return
	}
	_ = dst[n-1]
	if bias32 == 0 {
		for i, v := range src {
			val := v + fOff
			if val < fLo {
				val = fLo
			} else if val > fHi {
				val = fHi
			}
			dst[i] = byte(int32(val + 0.5))
		}
		return
	}
	for i, v := range src {
		val := v + fOff
		if val < fLo {
			val = fLo
		} else if val > fHi {
			val = fHi
		}
		dst[i] = byte(int32(val+fBias+0.5) - bias32)
	}
}

// storeComponentF32ToU16Generic 纯Go将float32样本偏移裁剪并按+0.5舍入按小端写入16位分量行
// 入参: dst 目标字节行, src 源float32行, fLo 裁剪下界, fHi 裁剪上界, fOff 直流偏移, fBias 非负平移量, bias32 整数回移量
func storeComponentF32ToU16Generic(dst []byte, src []float32, fLo, fHi, fOff, fBias float32, bias32 int32) {
	n := len(src)
	if n == 0 {
		return
	}
	_ = dst[n*2-1]
	if bias32 == 0 {
		for i, v := range src {
			val := v + fOff
			if val < fLo {
				val = fLo
			} else if val > fHi {
				val = fHi
			}
			binary.LittleEndian.PutUint16(dst[i*2:], uint16(int32(val+0.5)))
		}
		return
	}
	for i, v := range src {
		val := v + fOff
		if val < fLo {
			val = fLo
		} else if val > fHi {
			val = fHi
		}
		binary.LittleEndian.PutUint16(dst[i*2:], uint16(int32(val+fBias+0.5)-bias32))
	}
}

// ictInverseF32Generic 纯Go执行float32不可逆分量逆变换，显式禁止FMA保证跨架构逐位一致
// 入参: y 亮度/红输出平面, cb 蓝差/绿输出平面, cr 红差/蓝输出平面
func ictInverseF32Generic(y, cb, cr []float32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = cb[n-1]
	_ = cr[n-1]
	for i := range n {
		a, b, c := y[i], cb[i], cr[i]
		r := a + float32(ictCrR32*c)
		g := (a - float32(ictCbG32*b)) - float32(ictCrG32*c)
		bl := a + float32(ictCbB32*b)
		y[i], cb[i], cr[i] = r, g, bl
	}
}

// clampByteInt32 将32位整数裁剪到8位无符号字节范围
// 入参: v 整数值
// 返回: uint32 裁剪后的8位值
func clampByteInt32(v int32) uint32 {
	if v <= 0 {
		return 0
	}
	if v >= 255 {
		return 255
	}
	return uint32(v)
}

// sycc444ToRGBAOpaqueGeneric 纯Go使用Q16精确整数定点执行8位4:4:4不透明sYCC到RGBA行转换
// 入参: dst 目标RGBA行字节, y Y分量行, cb Cb分量行, cr Cr分量行
func sycc444ToRGBAOpaqueGeneric(dst, y, cb, cr []byte) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = cb[n-1]
	_ = cr[n-1]
	for i := range n {
		yv := int32(y[i])<<16 + syccQ16Half
		dcb := int32(cb[i]) - 128
		dcr := int32(cr[i]) - 128
		r := clampByteInt32((yv + dcr*syccQ16CrR) >> 16)
		g := clampByteInt32((yv + dcb*syccQ16CbG + dcr*syccQ16CrG) >> 16)
		b := clampByteInt32((yv + dcb*syccQ16CbB) >> 16)
		binary.LittleEndian.PutUint32(dst[i*4:], r|g<<8|b<<16|0xff000000)
	}
}

// sycc420ToRGBAOpaqueGeneric 纯Go使用Q16精确整数定点执行8位4:2:0/4:2:2不透明sYCC偶对齐行转换
// 入参: dst 目标RGBA行字节, y 长度为2*m的Y分量行, cb 长度为m的Cb分量行, cr 长度为m的Cr分量行
func sycc420ToRGBAOpaqueGeneric(dst, y, cb, cr []byte) {
	n := len(y) &^ 1
	if n == 0 {
		return
	}
	pairs := n >> 1
	_ = dst[n*4-1]
	_ = cb[pairs-1]
	_ = cr[pairs-1]
	for p := range pairs {
		dcb := int32(cb[p]) - 128
		dcr := int32(cr[p]) - 128
		rD := dcr * syccQ16CrR
		gD := dcb*syccQ16CbG + dcr*syccQ16CrG
		bD := dcb * syccQ16CbB
		i := p * 2
		y0 := int32(y[i])<<16 + syccQ16Half
		p0 := uint64(clampByteInt32((y0+rD)>>16)) | uint64(clampByteInt32((y0+gD)>>16))<<8 | uint64(clampByteInt32((y0+bD)>>16))<<16 | 0xff000000
		y1 := int32(y[i+1])<<16 + syccQ16Half
		p1 := uint64(clampByteInt32((y1+rD)>>16)) | uint64(clampByteInt32((y1+gD)>>16))<<8 | uint64(clampByteInt32((y1+bD)>>16))<<16 | 0xff000000
		binary.LittleEndian.PutUint64(dst[i*4:], p0|p1<<32)
	}
}

// sycc444ToRGBAGeneric 纯Go使用Q16精确整数定点执行8位4:4:4带Alpha的sYCC到NRGBA行转换
// 入参: dst 目标RGBA行字节, y Y分量行, cb Cb分量行, cr Cr分量行, alpha Alpha分量行
func sycc444ToRGBAGeneric(dst, y, cb, cr, alpha []byte) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = cb[n-1]
	_ = cr[n-1]
	_ = alpha[n-1]
	for i := range n {
		yv := int32(y[i])<<16 + syccQ16Half
		dcb := int32(cb[i]) - 128
		dcr := int32(cr[i]) - 128
		r := clampByteInt32((yv + dcr*syccQ16CrR) >> 16)
		g := clampByteInt32((yv + dcb*syccQ16CbG + dcr*syccQ16CrG) >> 16)
		b := clampByteInt32((yv + dcb*syccQ16CbB) >> 16)
		binary.LittleEndian.PutUint32(dst[i*4:], r|g<<8|b<<16|uint32(alpha[i])<<24)
	}
}

// sycc420ToRGBAGeneric 纯Go使用Q16精确整数定点执行8位4:2:0/4:2:2带Alpha的sYCC偶对齐行转换
// 入参: dst 目标RGBA行字节, y 长度为2*m的Y分量行, cb 长度为m的Cb分量行, cr 长度为m的Cr分量行, alpha 长度为2*m的Alpha分量行
func sycc420ToRGBAGeneric(dst, y, cb, cr, alpha []byte) {
	n := len(y) &^ 1
	if n == 0 {
		return
	}
	pairs := n >> 1
	_ = dst[n*4-1]
	_ = cb[pairs-1]
	_ = cr[pairs-1]
	_ = alpha[n-1]
	for p := range pairs {
		dcb := int32(cb[p]) - 128
		dcr := int32(cr[p]) - 128
		rD := dcr * syccQ16CrR
		gD := dcb*syccQ16CbG + dcr*syccQ16CrG
		bD := dcb * syccQ16CbB
		i := p * 2
		y0 := int32(y[i])<<16 + syccQ16Half
		p0 := uint64(clampByteInt32((y0+rD)>>16)) | uint64(clampByteInt32((y0+gD)>>16))<<8 | uint64(clampByteInt32((y0+bD)>>16))<<16 | uint64(alpha[i])<<24
		y1 := int32(y[i+1])<<16 + syccQ16Half
		p1 := uint64(clampByteInt32((y1+rD)>>16)) | uint64(clampByteInt32((y1+gD)>>16))<<8 | uint64(clampByteInt32((y1+bD)>>16))<<16 | uint64(alpha[i+1])<<24
		binary.LittleEndian.PutUint64(dst[i*4:], p0|p1<<32)
	}
}

// syccRGBAInPlaceGeneric 纯Go原地将RGBA行中的YCbCr三字节按Q16定点转换为RGB并保留Alpha字节
// 入参: pix 4字节像素行切片
func syccRGBAInPlaceGeneric(pix []byte) {
	n := len(pix) >> 2
	if n == 0 {
		return
	}
	_ = pix[n*4-1]
	for i := range n {
		off := i * 4
		yv := int32(pix[off])<<16 + syccQ16Half
		dcb := int32(pix[off+1]) - 128
		dcr := int32(pix[off+2]) - 128
		pix[off] = byte(clampByteInt32((yv + dcr*syccQ16CrR) >> 16))
		pix[off+1] = byte(clampByteInt32((yv + dcb*syccQ16CbG + dcr*syccQ16CrG) >> 16))
		pix[off+2] = byte(clampByteInt32((yv + dcb*syccQ16CbB) >> 16))
	}
}

// packRGBI32ToRGBAOpaqueGeneric 纯Go将8位无符号偏置int32三分量样本直写不透明RGBA行
// 入参: dst 目标RGBA行字节, r 红通道样本, g 绿通道样本, b 蓝通道样本
func packRGBI32ToRGBAOpaqueGeneric(dst []byte, r, g, b []int32) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = g[n-1]
	_ = b[n-1]
	for i := range n {
		rv := clampByteInt32(r[i] + 128)
		gv := clampByteInt32(g[i] + 128)
		bv := clampByteInt32(b[i] + 128)
		binary.LittleEndian.PutUint32(dst[i*4:], rv|gv<<8|bv<<16|0xff000000)
	}
}

// packRGBF32ToRGBAOpaqueGeneric 纯Go将8位无符号偏置float32三分量样本舍入裁剪直写不透明RGBA行
// 入参: dst 目标RGBA行字节, r 红通道样本, g 绿通道样本, b 蓝通道样本
func packRGBF32ToRGBAOpaqueGeneric(dst []byte, r, g, b []float32) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = g[n-1]
	_ = b[n-1]
	for i := range n {
		rv := r[i] + 128
		if rv < 0 {
			rv = 0
		} else if rv > 255 {
			rv = 255
		}
		gv := g[i] + 128
		if gv < 0 {
			gv = 0
		} else if gv > 255 {
			gv = 255
		}
		bv := b[i] + 128
		if bv < 0 {
			bv = 0
		} else if bv > 255 {
			bv = 255
		}
		binary.LittleEndian.PutUint32(dst[i*4:], uint32(int32(rv+0.5))|uint32(int32(gv+0.5))<<8|uint32(int32(bv+0.5))<<16|0xff000000)
	}
}

// packRGBAI32ToRGBAGeneric 纯Go将8位无符号偏置int32四分量样本直写RGBA行
// 入参: dst 目标RGBA行字节, r 红通道样本, g 绿通道样本, b 蓝通道样本, a 透明通道样本
func packRGBAI32ToRGBAGeneric(dst []byte, r, g, b, a []int32) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = g[n-1]
	_ = b[n-1]
	_ = a[n-1]
	for i := range n {
		rv := clampByteInt32(r[i] + 128)
		gv := clampByteInt32(g[i] + 128)
		bv := clampByteInt32(b[i] + 128)
		av := clampByteInt32(a[i] + 128)
		binary.LittleEndian.PutUint32(dst[i*4:], rv|gv<<8|bv<<16|av<<24)
	}
}

// packRGBAF32ToRGBAGeneric 纯Go将8位无符号偏置float32四分量样本舍入裁剪直写RGBA行
// 入参: dst 目标RGBA行字节, r 红通道样本, g 绿通道样本, b 蓝通道样本, a 透明通道样本
func packRGBAF32ToRGBAGeneric(dst []byte, r, g, b, a []float32) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = g[n-1]
	_ = b[n-1]
	_ = a[n-1]
	for i := range n {
		rv := r[i] + 128
		if rv < 0 {
			rv = 0
		} else if rv > 255 {
			rv = 255
		}
		gv := g[i] + 128
		if gv < 0 {
			gv = 0
		} else if gv > 255 {
			gv = 255
		}
		bv := b[i] + 128
		if bv < 0 {
			bv = 0
		} else if bv > 255 {
			bv = 255
		}
		av := a[i] + 128
		if av < 0 {
			av = 0
		} else if av > 255 {
			av = 255
		}
		binary.LittleEndian.PutUint32(dst[i*4:], uint32(int32(rv+0.5))|uint32(int32(gv+0.5))<<8|uint32(int32(bv+0.5))<<16|uint32(int32(av+0.5))<<24)
	}
}

// rctPackI32ToRGBAOpaqueGeneric 纯Go单趟融合执行int32 RCT逆变换与不透明RGBA8打包
// 入参: dst 目标RGBA行字节, y 亮度样本, cb 蓝差样本, cr 红差样本
func rctPackI32ToRGBAOpaqueGeneric(dst []byte, y, cb, cr []int32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = cb[n-1]
	_ = cr[n-1]
	for i := range n {
		a, b, c := y[i], cb[i], cr[i]
		g := a - ((b + c) >> 2)
		rv := clampByteInt32(c + g + 128)
		gv := clampByteInt32(g + 128)
		bv := clampByteInt32(b + g + 128)
		binary.LittleEndian.PutUint32(dst[i*4:], rv|gv<<8|bv<<16|0xff000000)
	}
}

// rctPackI32ToRGBAGeneric 纯Go单趟融合执行int32 RCT逆变换与带Alpha的RGBA8打包
// 入参: dst 目标RGBA行字节, y 亮度样本, cb 蓝差样本, cr 红差样本, alpha 透明通道样本
func rctPackI32ToRGBAGeneric(dst []byte, y, cb, cr, alpha []int32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = cb[n-1]
	_ = cr[n-1]
	_ = alpha[n-1]
	for i := range n {
		a, b, c := y[i], cb[i], cr[i]
		g := a - ((b + c) >> 2)
		rv := clampByteInt32(c + g + 128)
		gv := clampByteInt32(g + 128)
		bv := clampByteInt32(b + g + 128)
		av := clampByteInt32(alpha[i] + 128)
		binary.LittleEndian.PutUint32(dst[i*4:], rv|gv<<8|bv<<16|av<<24)
	}
}

// ictPackF32ToRGBAOpaqueGeneric 纯Go单趟融合执行float32 ICT逆变换与不透明RGBA8打包，显式禁止FMA保证逐位一致
// 入参: dst 目标RGBA行字节, y 亮度样本, cb 蓝差样本, cr 红差样本
func ictPackF32ToRGBAOpaqueGeneric(dst []byte, y, cb, cr []float32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = cb[n-1]
	_ = cr[n-1]
	for i := range n {
		a, b, c := y[i], cb[i], cr[i]
		r := (a + float32(ictCrR32*c)) + 128
		if r < 0 {
			r = 0
		} else if r > 255 {
			r = 255
		}
		g := ((a - float32(ictCbG32*b)) - float32(ictCrG32*c)) + 128
		if g < 0 {
			g = 0
		} else if g > 255 {
			g = 255
		}
		bl := (a + float32(ictCbB32*b)) + 128
		if bl < 0 {
			bl = 0
		} else if bl > 255 {
			bl = 255
		}
		binary.LittleEndian.PutUint32(dst[i*4:], uint32(int32(r+0.5))|uint32(int32(g+0.5))<<8|uint32(int32(bl+0.5))<<16|0xff000000)
	}
}

// ictPackF32ToRGBAGeneric 纯Go单趟融合执行float32 ICT逆变换与带Alpha的RGBA8打包，显式禁止FMA保证逐位一致
// 入参: dst 目标RGBA行字节, y 亮度样本, cb 蓝差样本, cr 红差样本, alpha 透明通道样本
func ictPackF32ToRGBAGeneric(dst []byte, y, cb, cr, alpha []float32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = cb[n-1]
	_ = cr[n-1]
	_ = alpha[n-1]
	for i := range n {
		a, b, c := y[i], cb[i], cr[i]
		r := (a + float32(ictCrR32*c)) + 128
		if r < 0 {
			r = 0
		} else if r > 255 {
			r = 255
		}
		g := ((a - float32(ictCbG32*b)) - float32(ictCrG32*c)) + 128
		if g < 0 {
			g = 0
		} else if g > 255 {
			g = 255
		}
		bl := (a + float32(ictCbB32*b)) + 128
		if bl < 0 {
			bl = 0
		} else if bl > 255 {
			bl = 255
		}
		av := alpha[i] + 128
		if av < 0 {
			av = 0
		} else if av > 255 {
			av = 255
		}
		binary.LittleEndian.PutUint32(dst[i*4:], uint32(int32(r+0.5))|uint32(int32(g+0.5))<<8|uint32(int32(bl+0.5))<<16|uint32(int32(av+0.5))<<24)
	}
}

// rctStoreU8Generic 纯Go单趟融合执行int32 RCT逆变换并将结果裁剪偏移写入三个8位分量行
// 入参: dst0 R目标行, dst1 G目标行, dst2 B目标行, y 亮度源行, cb 蓝差源行, cr 红差源行, lo 裁剪下界, hi 裁剪上界, off 直流偏移
func rctStoreU8Generic(dst0, dst1, dst2 []byte, y, cb, cr []int32, lo, hi, off int32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = dst0[n-1]
	_ = dst1[n-1]
	_ = dst2[n-1]
	_ = cb[n-1]
	_ = cr[n-1]
	for i := range n {
		a, b, c := y[i], cb[i], cr[i]
		g := a - ((b + c) >> 2)
		r := c + g
		bl := b + g
		if r < lo {
			r = lo
		} else if r > hi {
			r = hi
		}
		if g < lo {
			g = lo
		} else if g > hi {
			g = hi
		}
		if bl < lo {
			bl = lo
		} else if bl > hi {
			bl = hi
		}
		dst0[i] = byte(r + off)
		dst1[i] = byte(g + off)
		dst2[i] = byte(bl + off)
	}
}

// ictStoreU8Generic 纯Go单趟融合执行float32 ICT逆变换并将结果裁剪舍入写入三个8位分量行，显式禁止FMA保证逐位一致
// 入参: dst0 R目标行, dst1 G目标行, dst2 B目标行, y 亮度源行, cb 蓝差源行, cr 红差源行, fLo 裁剪下界, fHi 裁剪上界, fOff 直流偏移, fBias 非负平移量, bias32 整数回移量
func ictStoreU8Generic(dst0, dst1, dst2 []byte, y, cb, cr []float32, fLo, fHi, fOff, fBias float32, bias32 int32) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = dst0[n-1]
	_ = dst1[n-1]
	_ = dst2[n-1]
	_ = cb[n-1]
	_ = cr[n-1]
	for i := range n {
		a, b, c := y[i], cb[i], cr[i]
		r := (a + float32(ictCrR32*c)) + fOff
		if r < fLo {
			r = fLo
		} else if r > fHi {
			r = fHi
		}
		g := ((a - float32(ictCbG32*b)) - float32(ictCrG32*c)) + fOff
		if g < fLo {
			g = fLo
		} else if g > fHi {
			g = fHi
		}
		bl := (a + float32(ictCbB32*b)) + fOff
		if bl < fLo {
			bl = fLo
		} else if bl > fHi {
			bl = fHi
		}
		dst0[i] = byte(int32(r+fBias+0.5) - bias32)
		dst1[i] = byte(int32(g+fBias+0.5) - bias32)
		dst2[i] = byte(int32(bl+fBias+0.5) - bias32)
	}
}

// packRGBU8ToRGBAOpaqueGeneric 纯Go将8位三分量字节行打包写入不透明RGBA行
// 入参: dst 目标RGBA行字节, r 红通道行, g 绿通道行, b 蓝通道行
func packRGBU8ToRGBAOpaqueGeneric(dst, r, g, b []byte) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = g[n-1]
	_ = b[n-1]
	x := 0
	for ; x+4 <= n; x += 4 {
		p0 := uint64(r[x]) | uint64(g[x])<<8 | uint64(b[x])<<16 | 0xff000000
		p1 := uint64(r[x+1]) | uint64(g[x+1])<<8 | uint64(b[x+1])<<16 | 0xff000000
		p2 := uint64(r[x+2]) | uint64(g[x+2])<<8 | uint64(b[x+2])<<16 | 0xff000000
		p3 := uint64(r[x+3]) | uint64(g[x+3])<<8 | uint64(b[x+3])<<16 | 0xff000000
		binary.LittleEndian.PutUint64(dst[x*4:], p0|p1<<32)
		binary.LittleEndian.PutUint64(dst[x*4+8:], p2|p3<<32)
	}
	for ; x < n; x++ {
		binary.LittleEndian.PutUint32(dst[x*4:], uint32(r[x])|uint32(g[x])<<8|uint32(b[x])<<16|0xff000000)
	}
}

// packRGBAU8ToRGBAGeneric 纯Go将8位四分量字节行打包写入RGBA行
// 入参: dst 目标RGBA行字节, r 红通道行, g 绿通道行, b 蓝通道行, a 透明通道行
func packRGBAU8ToRGBAGeneric(dst, r, g, b, a []byte) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = g[n-1]
	_ = b[n-1]
	_ = a[n-1]
	x := 0
	for ; x+4 <= n; x += 4 {
		p0 := uint64(r[x]) | uint64(g[x])<<8 | uint64(b[x])<<16 | uint64(a[x])<<24
		p1 := uint64(r[x+1]) | uint64(g[x+1])<<8 | uint64(b[x+1])<<16 | uint64(a[x+1])<<24
		p2 := uint64(r[x+2]) | uint64(g[x+2])<<8 | uint64(b[x+2])<<16 | uint64(a[x+2])<<24
		p3 := uint64(r[x+3]) | uint64(g[x+3])<<8 | uint64(b[x+3])<<16 | uint64(a[x+3])<<24
		binary.LittleEndian.PutUint64(dst[x*4:], p0|p1<<32)
		binary.LittleEndian.PutUint64(dst[x*4+8:], p2|p3<<32)
	}
	for ; x < n; x++ {
		binary.LittleEndian.PutUint32(dst[x*4:], uint32(r[x])|uint32(g[x])<<8|uint32(b[x])<<16|uint32(a[x])<<24)
	}
}

// deinterleaveRGBA8Generic 纯Go单趟解交错8位RGBA像素行到4个通道平面
// 入参: rDst 红通道目标行, gDst 绿通道目标行, bDst 蓝通道目标行, aDst 透明通道目标行, src 交错RGBA源行
func deinterleaveRGBA8Generic(rDst, gDst, bDst, aDst, src []byte) {
	n := len(rDst)
	if n == 0 {
		return
	}
	_ = gDst[n-1]
	_ = bDst[n-1]
	_ = aDst[n-1]
	_ = src[n*4-1]
	for i := range n {
		off := i << 2
		rDst[i] = src[off]
		gDst[i] = src[off+1]
		bDst[i] = src[off+2]
		aDst[i] = src[off+3]
	}
}

// ictInverseF64Generic 纯Go执行float64不可逆分量逆变换，显式禁止FMA保证跨架构逐位一致
// 入参: y 亮度/红输出平面, cb 蓝差/绿输出平面, cr 红差/蓝输出平面
func ictInverseF64Generic(y, cb, cr []float64) {
	n := len(y)
	if n == 0 {
		return
	}
	_ = cb[n-1]
	_ = cr[n-1]
	for i := range n {
		a, b, c := y[i], cb[i], cr[i]
		r := a + float64(ictCrR64*c)
		g := (a - float64(ictCbG64*b)) - float64(ictCrG64*c)
		bl := a + float64(ictCbB64*b)
		y[i], cb[i], cr[i] = r, g, bl
	}
}

// ictForwardF64Generic 纯Go执行float64不可逆分量正变换，显式禁止FMA保证跨架构逐位一致
// 入参: r 红/亮度输出平面, g 绿/蓝差输出平面, b 蓝/红差输出平面
func ictForwardF64Generic(r, g, b []float64) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = g[n-1]
	_ = b[n-1]
	for i := range n {
		a, bv, c := r[i], g[i], b[i]
		yv := (float64(ictFwdYR64*a) + float64(ictFwdYG64*bv)) + float64(ictFwdYB64*c)
		cb := (float64(ictFwdCbR64*a) - float64(ictFwdCbG64*bv)) + float64(ictFwdCbB64*c)
		cr := (float64(ictFwdCrR64*a) - float64(ictFwdCrG64*bv)) - float64(ictFwdCrB64*c)
		r[i], g[i], b[i] = yv, cb, cr
	}
}

// rctInverseI64Generic 纯Go执行int64可逆分量逆变换并校验算术范围
// 入参: y 亮度/红输出平面, cb 蓝差/绿输出平面, cr 红差/蓝输出平面
// 返回: bool 输入是否全部在合法算术范围内
func rctInverseI64Generic(y, cb, cr []int64) bool {
	n := len(y)
	if n == 0 {
		return true
	}
	_ = cb[n-1]
	_ = cr[n-1]
	for i := range n {
		a, b, c := y[i], cb[i], cr[i]
		if a < -rctI64Range || a > rctI64Range || b < -rctI64Range || b > rctI64Range || c < -rctI64Range || c > rctI64Range {
			return false
		}
		g := a - ((b + c) >> 2)
		y[i], cb[i], cr[i] = c+g, g, b+g
	}
	return true
}

// rctForwardI64Generic 纯Go执行int64可逆分量正变换并校验算术范围
// 入参: r 红/亮度输出平面, g 绿/蓝差输出平面, b 蓝/红差输出平面
// 返回: bool 输入是否全部在合法算术范围内
func rctForwardI64Generic(r, g, b []int64) bool {
	n := len(r)
	if n == 0 {
		return true
	}
	_ = g[n-1]
	_ = b[n-1]
	for i := range n {
		a, bv, c := r[i], g[i], b[i]
		if a < -rctI64Range || a > rctI64Range || bv < -rctI64Range || bv > rctI64Range || c < -rctI64Range || c > rctI64Range {
			return false
		}
		r[i], g[i], b[i] = (a+2*bv+c)>>2, c-bv, a-bv
	}
	return true
}

// dequantStripeF32U32ColGeneric 纯Go将4行条带列优先32位幅度反量化写回4行float32目标切片
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, commonHalf 统一中点偏移, scale 量化步长
func dequantStripeF32U32ColGeneric(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []float32, commonHalf, scale float64) {
	n := len(cols)
	if n == 0 {
		return
	}
	_ = mag32[n*4-1]
	_ = dst0[n-1]
	_ = dst1[n-1]
	_ = dst2[n-1]
	_ = dst3[n-1]
	dsts := [4][]float32{dst0, dst1, dst2, dst3}
	for cx, col := range cols {
		sig := (col >> 1) & 0xf
		if sig == 0 {
			continue
		}
		negBits := col >> 9
		mCol := cx << 2
		for sig != 0 {
			r := bits.TrailingZeros32(sig)
			sig &= sig - 1
			if v := mag32[mCol+r]; v != 0 {
				val := float32((float64(v) + commonHalf) * scale)
				dsts[r][cx] = math.Float32frombits(math.Float32bits(val) ^ (((negBits >> uint(r)) & 1) << 31))
			}
		}
	}
}

// storeStripeI32U32ColGeneric 纯Go将4行条带列优先32位无损幅度写回4行int32目标切片
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, midBit 统一中点位掩码
func storeStripeI32U32ColGeneric(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []int32, midBit uint32) {
	n := len(cols)
	if n == 0 {
		return
	}
	_ = mag32[n*4-1]
	_ = dst0[n-1]
	_ = dst1[n-1]
	_ = dst2[n-1]
	_ = dst3[n-1]
	dsts := [4][]int32{dst0, dst1, dst2, dst3}
	for cx, col := range cols {
		sig := (col >> 1) & 0xf
		if sig == 0 {
			continue
		}
		negBits := col >> 9
		mCol := cx << 2
		for sig != 0 {
			r := bits.TrailingZeros32(sig)
			sig &= sig - 1
			if v := mag32[mCol+r]; v != 0 {
				val := int32(v | midBit)
				neg := -int32((negBits >> uint(r)) & 1)
				dsts[r][cx] = (val ^ neg) - neg
			}
		}
	}
}

// dequantStripeF64U32ColGeneric 纯Go将4行条带列优先32位幅度反量化写回4行float64目标切片
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, commonHalf 统一中点偏移, scale 量化步长
func dequantStripeF64U32ColGeneric(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []float64, commonHalf, scale float64) {
	n := len(cols)
	if n == 0 {
		return
	}
	_ = mag32[n*4-1]
	_ = dst0[n-1]
	_ = dst1[n-1]
	_ = dst2[n-1]
	_ = dst3[n-1]
	dsts := [4][]float64{dst0, dst1, dst2, dst3}
	for cx, col := range cols {
		sig := (col >> 1) & 0xf
		if sig == 0 {
			continue
		}
		negBits := col >> 9
		mCol := cx << 2
		for sig != 0 {
			r := bits.TrailingZeros32(sig)
			sig &= sig - 1
			if v := mag32[mCol+r]; v != 0 {
				val := (float64(v) + commonHalf) * scale
				dsts[r][cx] = math.Float64frombits(math.Float64bits(val) ^ (uint64((negBits>>uint(r))&1) << 63))
			}
		}
	}
}

// dequantStripeF32U32ColSPPGeneric 纯Go按colVisMask双中点选择将SPP截断条带反量化写回4行float32目标切片
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, visHalf 末遍已访问中点偏移, unvisHalf 末遍未访问中点偏移, scale 量化步长
func dequantStripeF32U32ColSPPGeneric(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []float32, visHalf, unvisHalf, scale float64) {
	n := len(cols)
	if n == 0 {
		return
	}
	_ = mag32[n*4-1]
	_ = dst0[n-1]
	_ = dst1[n-1]
	_ = dst2[n-1]
	_ = dst3[n-1]
	dsts := [4][]float32{dst0, dst1, dst2, dst3}
	for cx, col := range cols {
		sig := (col >> 1) & 0xf
		if sig == 0 {
			continue
		}
		negBits := col >> 9
		visBits := col >> 16
		mCol := cx << 2
		for sig != 0 {
			r := bits.TrailingZeros32(sig)
			sig &= sig - 1
			if v := mag32[mCol+r]; v != 0 {
				half := unvisHalf
				if (visBits>>uint(r))&1 != 0 {
					half = visHalf
				}
				val := float32((float64(v) + half) * scale)
				dsts[r][cx] = math.Float32frombits(math.Float32bits(val) ^ (((negBits >> uint(r)) & 1) << 31))
			}
		}
	}
}

// storeStripeI32U32ColSPPGeneric 纯Go按colVisMask双中点选择将SPP截断条带无损幅度写回4行int32目标切片
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, visMid 末遍已访问中点位掩码, unvisMid 末遍未访问中点位掩码
func storeStripeI32U32ColSPPGeneric(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []int32, visMid, unvisMid uint32) {
	n := len(cols)
	if n == 0 {
		return
	}
	_ = mag32[n*4-1]
	_ = dst0[n-1]
	_ = dst1[n-1]
	_ = dst2[n-1]
	_ = dst3[n-1]
	dsts := [4][]int32{dst0, dst1, dst2, dst3}
	for cx, col := range cols {
		sig := (col >> 1) & 0xf
		if sig == 0 {
			continue
		}
		negBits := col >> 9
		visBits := col >> 16
		mCol := cx << 2
		for sig != 0 {
			r := bits.TrailingZeros32(sig)
			sig &= sig - 1
			if v := mag32[mCol+r]; v != 0 {
				mid := unvisMid
				if (visBits>>uint(r))&1 != 0 {
					mid = visMid
				}
				val := int32(v | mid)
				neg := -int32((negBits >> uint(r)) & 1)
				dsts[r][cx] = (val ^ neg) - neg
			}
		}
	}
}

// dequantStripeF64U32ColSPPGeneric 纯Go按colVisMask双中点选择将SPP截断条带反量化写回4行float64目标切片
// 入参: cols 条带列状态切片, mag32 条带列优先32位幅度切片, dst0 第0行目标, dst1 第1行目标, dst2 第2行目标, dst3 第3行目标, visHalf 末遍已访问中点偏移, unvisHalf 末遍未访问中点偏移, scale 量化步长
func dequantStripeF64U32ColSPPGeneric(cols, mag32 []uint32, dst0, dst1, dst2, dst3 []float64, visHalf, unvisHalf, scale float64) {
	n := len(cols)
	if n == 0 {
		return
	}
	_ = mag32[n*4-1]
	_ = dst0[n-1]
	_ = dst1[n-1]
	_ = dst2[n-1]
	_ = dst3[n-1]
	dsts := [4][]float64{dst0, dst1, dst2, dst3}
	for cx, col := range cols {
		sig := (col >> 1) & 0xf
		if sig == 0 {
			continue
		}
		negBits := col >> 9
		visBits := col >> 16
		mCol := cx << 2
		for sig != 0 {
			r := bits.TrailingZeros32(sig)
			sig &= sig - 1
			if v := mag32[mCol+r]; v != 0 {
				half := unvisHalf
				if (visBits>>uint(r))&1 != 0 {
					half = visHalf
				}
				val := (float64(v) + half) * scale
				dsts[r][cx] = math.Float64frombits(math.Float64bits(val) ^ (uint64((negBits>>uint(r))&1) << 63))
			}
		}
	}
}

// waveletRows53InverseInterleaved4TailI32 完成4行交错5/3水平逆变换的尾标量循环与边界写出
// 入参: data 连续4行起点, stride 行跨度, w 有效宽度, even 起点奇偶性, srcOff 读起点偏移, mainPairs 主循环总对数, donePairs 已向量处理对数, state 4行状态数组
func waveletRows53InverseInterleaved4TailI32(data []int32, stride, w, even, srcOff, mainPairs, donePairs int, state *[8]int32) {
	for r := range 4 {
		row := data[r*stride : r*stride+w]
		hPrev, ePrev := state[r], state[4+r]
		for t := donePairs; t < mainPairs; t++ {
			s := srcOff + t*2
			l, h := row[s], row[s+1]
			e := l - ((hPrev + h + 2) >> 2)
			row[s-2] = ePrev
			row[s-1] = hPrev + ((ePrev + e) >> 1)
			hPrev, ePrev = h, e
		}
		if w&1 == even {
			row[w-2] = ePrev
			row[w-1] = hPrev + ((ePrev + ePrev) >> 1)
			continue
		}
		eLast := row[w-1] - ((hPrev + hPrev + 2) >> 2)
		row[w-3] = ePrev
		row[w-2] = hPrev + ((ePrev + eLast) >> 1)
		row[w-1] = eLast
	}
}

// waveletRows53InverseInterleaved4Generic 纯Go原地执行4行交错int32水平5/3逆小波变换
// 入参: data 连续4行起点, stride 行跨度, w 有效宽度, originX 横轴起点
func waveletRows53InverseInterleaved4Generic(data []int32, stride, w, originX int) {
	if w <= 0 {
		return
	}
	even := originX & 1
	if w == 1 {
		if even != 0 {
			for r := range 4 {
				data[r*stride] >>= 1
			}
		}
		return
	}
	if w == 2 && even == 1 {
		for r := range 4 {
			row := data[r*stride : r*stride+2]
			h0 := row[0]
			e0 := row[1] - ((h0 + h0 + 2) >> 2)
			row[0] = h0 + ((e0 + e0) >> 1)
			row[1] = e0
		}
		return
	}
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
	waveletRows53InverseInterleaved4TailI32(data, stride, w, even, srcOff, mainPairs, 0, &state)
}

// waveletRows53Inverse4TailI32 完成4行分区5/3水平逆变换的尾标量循环与边界写出
// 入参: data 连续4行起点, stride 行跨度, w 有效宽度, even 起点奇偶性, lowCount 低频样本数, dstOff 写起点偏移, hiOff 高频读起点偏移, mainPairs 主循环总对数, donePairs 已向量处理对数, loBuf 4行低频拷贝缓冲, state 4行状态数组
func waveletRows53Inverse4TailI32(data []int32, stride, w, even, lowCount, dstOff, hiOff, mainPairs, donePairs int, loBuf []int32, state *[8]int32) {
	for r := range 4 {
		row := data[r*stride : r*stride+w]
		lo := loBuf[r*lowCount : (r+1)*lowCount]
		hPrev, ePrev := state[r], state[4+r]
		for t := donePairs; t < mainPairs; t++ {
			l, h := lo[t+1], row[hiOff+t]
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
		eLast := lo[lowCount-1] - ((hPrev + hPrev + 2) >> 2)
		row[w-3] = ePrev
		row[w-2] = hPrev + ((ePrev + eLast) >> 1)
		row[w-1] = eLast
	}
}

// waveletRows53Inverse4Generic 纯Go原地执行4行分区int32水平5/3逆小波变换
// 入参: data 连续4行起点, stride 行跨度, w 有效宽度, originX 横轴起点, loBuf 长度不小于4*lowCount的低频临时缓冲
func waveletRows53Inverse4Generic(data []int32, stride, w, originX int, loBuf []int32) {
	if w <= 0 {
		return
	}
	even := originX & 1
	if w == 1 {
		if even != 0 {
			for r := range 4 {
				data[r*stride] >>= 1
			}
		}
		return
	}
	lowCount := (w + 1 - even) / 2
	highCount := w - lowCount
	if w == 2 && even == 1 {
		for r := range 4 {
			row := data[r*stride : r*stride+2]
			l0, h0 := row[0], row[1]
			e0 := l0 - ((h0 + h0 + 2) >> 2)
			row[0] = h0 + ((e0 + e0) >> 1)
			row[1] = e0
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
	waveletRows53Inverse4TailI32(data, stride, w, even, lowCount, dstOff, hiOff, mainPairs, 0, loBuf, &state)
}

// waveletRows53Forward4TailI32 完成4行交错5/3水平正变换的尾标量循环、边界写出与高频回拷
// 入参: data 连续4行起点, stride 行跨度, w 有效宽度, even 起点奇偶性, lowCount 低频样本数, highCount 高频样本数, srcOff 源读起点偏移, dstLoOff 低频写起点偏移, dstHiOff 高频写起点偏移, mainPairs 主循环总对数, donePairs 已向量处理对数, hiBuf 4行高频暂存缓冲, state 4行状态数组
func waveletRows53Forward4TailI32(data []int32, stride, w, even, lowCount, highCount, srcOff, dstLoOff, dstHiOff, mainPairs, donePairs int, hiBuf []int32, state *[8]int32) {
	for r := range 4 {
		row := data[r*stride : r*stride+w]
		hi := hiBuf[r*highCount : (r+1)*highCount]
		sPrev, dPrev := state[r], state[4+r]
		for t := donePairs; t < mainPairs; t++ {
			srcIdx := srcOff + t*2
			dCur, sNext := row[srcIdx], row[srcIdx+1]
			dOut := dCur - ((sPrev + sNext) >> 1)
			hi[dstHiOff+t] = dOut
			row[dstLoOff+t] = sPrev + ((dPrev + dOut + 2) >> 2)
			sPrev, dPrev = sNext, dOut
		}
		if (even == 0 && lowCount == highCount) || (even == 1 && highCount > lowCount) {
			dLast := row[w-1] - ((sPrev + sPrev) >> 1)
			hi[highCount-1] = dLast
			row[lowCount-1] = sPrev + ((dPrev + dLast + 2) >> 2)
		} else {
			row[lowCount-1] = sPrev + ((dPrev + dPrev + 2) >> 2)
		}
		copy(row[lowCount:w], hi)
	}
}

// waveletRows53Forward4Generic 纯Go原地执行4行交错int32水平5/3正小波变换并分区写回
// 入参: data 连续4行起点, stride 行跨度, w 有效宽度, originX 横轴起点, hiBuf 长度不小于4*highCount的高频临时缓冲
func waveletRows53Forward4Generic(data []int32, stride, w, originX int, hiBuf []int32) {
	if w <= 0 {
		return
	}
	even := originX & 1
	if w == 1 {
		if even != 0 {
			for r := range 4 {
				data[r*stride] <<= 1
			}
		}
		return
	}
	lowCount := (w + 1 - even) / 2
	highCount := w - lowCount
	if w < 10 {
		scratch := hiBuf[:w]
		for r := range 4 {
			row := data[r*stride : r*stride+w]
			wavelet53ForwardInto(scratch, row, originX)
			waveletRepack(row, scratch, originX)
		}
		return
	}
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
	waveletRows53Forward4TailI32(data, stride, w, even, lowCount, highCount, srcOff, dstLoOff, dstHiOff, mainPairs, 0, hiBuf, &state)
}

// lift97ColInvStepF64Generic 纯Go执行9/7 float64垂直逆变换单步融合提升（显式禁止FMA）
// 入参: outEven 偶输出行, outOdd 奇输出行, loSrc 未缩放低频源行, hiSrc 未缩放高频源行, state 4行状态缓冲
func lift97ColInvStepF64Generic(outEven, outOdd, loSrc, hiSrc []float64, state *[4 * 64]float64) {
	n := len(outEven)
	if n == 0 {
		return
	}
	_ = outOdd[n-1]
	_ = loSrc[n-1]
	_ = hiSrc[n-1]
	sH0 := state[0:n]
	sE1 := state[64 : 64+n]
	sO1 := state[128 : 128+n]
	sE2 := state[192 : 192+n]
	for i := range n {
		l0 := loSrc[i] * liftScale
		h0 := hiSrc[i] * invLiftScale
		prevH0, prevE1, prevO1, prevE2 := sH0[i], sE1[i], sO1[i], sE2[i]
		e1 := l0 + float64((-liftDelta)*(prevH0+h0))
		o1 := prevH0 + float64((-liftGamma)*(prevE1+e1))
		e2 := prevE1 + float64((-liftBeta)*(prevO1+o1))
		o2 := prevO1 + float64((-liftAlpha)*(prevE2+e2))
		outEven[i] = prevE2
		outOdd[i] = o2
		sH0[i], sE1[i], sO1[i], sE2[i] = h0, e1, o1, e2
	}
}

// lift97ColFwdStepF64Generic 纯Go执行9/7 float64垂直正变换单步融合提升与缩放（显式禁止FMA）
// 入参: outLo 低频输出行, outHi 高频输出行, oSrc 奇源行, eSrc 偶源行, state 4行状态缓冲
func lift97ColFwdStepF64Generic(outLo, outHi, oSrc, eSrc []float64, state *[4 * 64]float64) {
	n := len(outLo)
	if n == 0 {
		return
	}
	_ = outHi[n-1]
	_ = oSrc[n-1]
	_ = eSrc[n-1]
	sE0 := state[0:n]
	sO1 := state[64 : 64+n]
	sE1 := state[128 : 128+n]
	sO2 := state[192 : 192+n]
	for i := range n {
		prevE0, prevO1, prevE1, prevO2 := sE0[i], sO1[i], sE1[i], sO2[i]
		eIn := eSrc[i]
		o1 := oSrc[i] + float64(liftAlpha*(prevE0+eIn))
		e1 := prevE0 + float64(liftBeta*(prevO1+o1))
		o2 := prevO1 + float64(liftGamma*(prevE1+e1))
		e2 := prevE1 + float64(liftDelta*(prevO2+o2))
		outLo[i] = e2 * invLiftScale
		outHi[i] = prevO2 * liftScale
		sE0[i], sO1[i], sE1[i], sO2[i] = eIn, o1, e1, o2
	}
}

// lift97ColInvStepF32Generic 纯Go执行9/7 float32垂直逆变换单步融合提升（显式禁止FMA）
// 入参: outEven 偶输出行, outOdd 奇输出行, loSrc 未缩放低频源行, hiSrc 未缩放高频源行, state 4行状态缓冲
func lift97ColInvStepF32Generic(outEven, outOdd, loSrc, hiSrc []float32, state *[4 * 64]float32) {
	n := len(outEven)
	if n == 0 {
		return
	}
	_ = outOdd[n-1]
	_ = loSrc[n-1]
	_ = hiSrc[n-1]
	sH0 := state[0:n]
	sE1 := state[64 : 64+n]
	sO1 := state[128 : 128+n]
	sE2 := state[192 : 192+n]
	for i := range n {
		l0 := loSrc[i] * liftScale32
		h0 := hiSrc[i] * invLiftScale32
		prevH0, prevE1, prevO1, prevE2 := sH0[i], sE1[i], sO1[i], sE2[i]
		e1 := l0 + float32((-liftDelta32)*(prevH0+h0))
		o1 := prevH0 + float32((-liftGamma32)*(prevE1+e1))
		e2 := prevE1 + float32((-liftBeta32)*(prevO1+o1))
		o2 := prevO1 + float32((-liftAlpha32)*(prevE2+e2))
		outEven[i] = prevE2
		outOdd[i] = o2
		sH0[i], sE1[i], sO1[i], sE2[i] = h0, e1, o1, e2
	}
}

// waveletRow97InverseF64Tail 完成单行9/7 float64流式逆变换的尾标量循环与边界排空
// 入参: row 目标行, loScratch 低频备份行, even 起点奇偶性, lowCount 低频数, highCount 高频数, dstOff 写起点, hiOff 高频读起点, mainPairs 主循环总对数, donePairs 已向量处理对数, state 4状态数组
func waveletRow97InverseF64Tail(row, loScratch []float64, even, lowCount, highCount, dstOff, hiOff, mainPairs, donePairs int, state *[4]float64) {
	w := len(row)
	sH0, sE1, sO1, sE2 := state[0], state[1], state[2], state[3]
	for t := donePairs; t < mainPairs; t++ {
		l0 := loScratch[2+t] * liftScale
		h0 := row[hiOff+t] * invLiftScale
		e1 := l0 + float64((-liftDelta)*(sH0+h0))
		o1 := sH0 + float64((-liftGamma)*(sE1+e1))
		e2 := sE1 + float64((-liftBeta)*(sO1+o1))
		o2 := sO1 + float64((-liftAlpha)*(sE2+e2))
		d := dstOff + t*2
		row[d] = sE2
		row[d+1] = o2
		sH0, sE1, sO1, sE2 = h0, e1, o1, e2
	}
	if w&1 == even {
		o1Last := sH0 + float64((-liftGamma)*(sE1+sE1))
		e2Last := sE1 + float64((-liftBeta)*(sO1+o1Last))
		o2Prev := sO1 + float64((-liftAlpha)*(sE2+e2Last))
		o2Last := o1Last + float64((-liftAlpha)*(e2Last+e2Last))
		row[w-4] = sE2
		row[w-3] = o2Prev
		row[w-2] = e2Last
		row[w-1] = o2Last
		return
	}
	l0Last := loScratch[lowCount-1] * liftScale
	e1Last := l0Last + float64((-liftDelta)*(sH0+sH0))
	o1Last := sH0 + float64((-liftGamma)*(sE1+e1Last))
	e2Prev := sE1 + float64((-liftBeta)*(sO1+o1Last))
	o2Prev := sO1 + float64((-liftAlpha)*(sE2+e2Prev))
	e2Last := e1Last + float64((-liftBeta)*(o1Last+o1Last))
	o2Last := o1Last + float64((-liftAlpha)*(e2Prev+e2Last))
	row[w-5] = sE2
	row[w-4] = o2Prev
	row[w-3] = e2Prev
	row[w-2] = o2Last
	row[w-1] = e2Last
}

// waveletRow97ForwardF64Tail 完成单行9/7 float64流式正变换的尾标量循环、边界排空与高频回拷
// 入参: row 源/目标行, hiScratch 高频暂存行, even 起点奇偶性, lowCount 低频数, highCount 高频数, srcOff 源读起点, dstLoOff 低频写起点, dstHiOff 高频写起点, mainPairs 主循环总对数, donePairs 已向量处理对数, state 4状态数组
func waveletRow97ForwardF64Tail(row, hiScratch []float64, even, lowCount, highCount, srcOff, dstLoOff, dstHiOff, mainPairs, donePairs int, state *[4]float64) {
	w := len(row)
	sE0, sO1, sE1, sO2 := state[0], state[1], state[2], state[3]
	for t := donePairs; t < mainPairs; t++ {
		srcIdx := srcOff + t*2
		oIn, eIn := row[srcIdx], row[srcIdx+1]
		o1 := oIn + float64(liftAlpha*(sE0+eIn))
		e1 := sE0 + float64(liftBeta*(sO1+o1))
		o2 := sO1 + float64(liftGamma*(sE1+e1))
		e2 := sE1 + float64(liftDelta*(sO2+o2))
		row[dstLoOff+t] = e2 * invLiftScale
		hiScratch[dstHiOff+t] = sO2 * liftScale
		sE0, sO1, sE1, sO2 = eIn, o1, e1, o2
	}
	if (even == 0 && lowCount == highCount) || (even == 1 && highCount > lowCount) {
		o1Last := row[w-1] + float64(liftAlpha*(sE0+sE0))
		e1Last := sE0 + float64(liftBeta*(sO1+o1Last))
		o2Prev := sO1 + float64(liftGamma*(sE1+e1Last))
		e2Prev := sE1 + float64(liftDelta*(sO2+o2Prev))
		o2Last := o1Last + float64(liftGamma*(e1Last+e1Last))
		e2Last := e1Last + float64(liftDelta*(o2Prev+o2Last))
		row[lowCount-2] = e2Prev * invLiftScale
		row[lowCount-1] = e2Last * invLiftScale
		hiScratch[highCount-3] = sO2 * liftScale
		hiScratch[highCount-2] = o2Prev * liftScale
		hiScratch[highCount-1] = o2Last * liftScale
	} else {
		e1Last := sE0 + float64(liftBeta*(sO1+sO1))
		o2Last := sO1 + float64(liftGamma*(sE1+e1Last))
		e2Prev := sE1 + float64(liftDelta*(sO2+o2Last))
		e2Last := e1Last + float64(liftDelta*(o2Last+o2Last))
		row[lowCount-2] = e2Prev * invLiftScale
		row[lowCount-1] = e2Last * invLiftScale
		hiScratch[highCount-2] = sO2 * liftScale
		hiScratch[highCount-1] = o2Last * liftScale
	}
	copy(row[lowCount:w], hiScratch[:highCount])
}

// waveletRow97InverseF32Tail 完成单行9/7 float32流式逆变换的尾标量循环与边界排空
// 入参: row 目标行, loScratch 低频备份行, even 起点奇偶性, lowCount 低频数, highCount 高频数, dstOff 写起点, hiOff 高频读起点, mainPairs 主循环总对数, donePairs 已向量处理对数, state 4状态数组
func waveletRow97InverseF32Tail(row, loScratch []float32, even, lowCount, highCount, dstOff, hiOff, mainPairs, donePairs int, state *[4]float32) {
	w := len(row)
	sH0, sE1, sO1, sE2 := state[0], state[1], state[2], state[3]
	for t := donePairs; t < mainPairs; t++ {
		l0 := loScratch[2+t] * liftScale32
		h0 := row[hiOff+t] * invLiftScale32
		e1 := l0 + float32((-liftDelta32)*(sH0+h0))
		o1 := sH0 + float32((-liftGamma32)*(sE1+e1))
		e2 := sE1 + float32((-liftBeta32)*(sO1+o1))
		o2 := sO1 + float32((-liftAlpha32)*(sE2+e2))
		d := dstOff + t*2
		row[d] = sE2
		row[d+1] = o2
		sH0, sE1, sO1, sE2 = h0, e1, o1, e2
	}
	if w&1 == even {
		o1Last := sH0 + float32((-liftGamma32)*(sE1+sE1))
		e2Last := sE1 + float32((-liftBeta32)*(sO1+o1Last))
		o2Prev := sO1 + float32((-liftAlpha32)*(sE2+e2Last))
		o2Last := o1Last + float32((-liftAlpha32)*(e2Last+e2Last))
		row[w-4] = sE2
		row[w-3] = o2Prev
		row[w-2] = e2Last
		row[w-1] = o2Last
		return
	}
	l0Last := loScratch[lowCount-1] * liftScale32
	e1Last := l0Last + float32((-liftDelta32)*(sH0+sH0))
	o1Last := sH0 + float32((-liftGamma32)*(sE1+e1Last))
	e2Prev := sE1 + float32((-liftBeta32)*(sO1+o1Last))
	o2Prev := sO1 + float32((-liftAlpha32)*(sE2+e2Prev))
	e2Last := e1Last + float32((-liftBeta32)*(o1Last+o1Last))
	o2Last := o1Last + float32((-liftAlpha32)*(e2Prev+e2Last))
	row[w-5] = sE2
	row[w-4] = o2Prev
	row[w-3] = e2Prev
	row[w-2] = o2Last
	row[w-1] = e2Last
}

// bswapU16Generic 纯Go将小端uint16字节行翻转为大端uint16字节行
// 入参: dst 大端输出行, src 小端输入行
func bswapU16Generic(dst, src []byte) {
	n := len(src) >> 1
	if n == 0 {
		return
	}
	_ = dst[n*2-1]
	_ = src[n*2-1]
	for i := range n {
		off := i * 2
		dst[off], dst[off+1] = src[off+1], src[off]
	}
}

// packRGBU16ToRGBA64OpaqueGeneric 纯Go将3个小端uint16分量行翻转字节序并打包为不透明大端RGBA64行
// 入参: dst 目标RGBA64行字节, r 红通道小端行, g 绿通道小端行, b 蓝通道小端行
func packRGBU16ToRGBA64OpaqueGeneric(dst, r, g, b []byte) {
	n := len(r) >> 1
	if n == 0 {
		return
	}
	_ = dst[n*8-1]
	_ = r[n*2-1]
	_ = g[n*2-1]
	_ = b[n*2-1]
	for i := range n {
		so := i * 2
		do := i * 8
		dst[do], dst[do+1] = r[so+1], r[so]
		dst[do+2], dst[do+3] = g[so+1], g[so]
		dst[do+4], dst[do+5] = b[so+1], b[so]
		dst[do+6], dst[do+7] = 0xff, 0xff
	}
}

// packRGBAU16ToRGBA64Generic 纯Go将4个小端uint16分量行翻转字节序并打包为大端RGBA64行
// 入参: dst 目标RGBA64行字节, r 红通道小端行, g 绿通道小端行, b 蓝通道小端行, a 透明通道小端行
func packRGBAU16ToRGBA64Generic(dst, r, g, b, a []byte) {
	n := len(r) >> 1
	if n == 0 {
		return
	}
	_ = dst[n*8-1]
	_ = r[n*2-1]
	_ = g[n*2-1]
	_ = b[n*2-1]
	_ = a[n*2-1]
	for i := range n {
		so := i * 2
		do := i * 8
		dst[do], dst[do+1] = r[so+1], r[so]
		dst[do+2], dst[do+3] = g[so+1], g[so]
		dst[do+4], dst[do+5] = b[so+1], b[so]
		dst[do+6], dst[do+7] = a[so+1], a[so]
	}
}

// scale12ToU16 将12位无符号样本无除法精确缩放为16位满量程样本，对全范围与(min(v,4095)*65535+2047)/4095逐值等价
// 入参: v 原始小端16位样本
// 返回: uint16 16位满量程样本
func scale12ToU16(v uint16) uint16 {
	if v > 4095 {
		v = 4095
	}
	return (v << 4) + uint16((uint32(v+136)*61456)>>24)
}

// scale12ToU16BEGeneric 纯Go将小端12位uint16行无损缩放并按大端写出
// 入参: dst 大端16位输出行, src 小端12位输入行
func scale12ToU16BEGeneric(dst, src []byte) {
	n := len(src) >> 1
	if n == 0 {
		return
	}
	_ = dst[n*2-1]
	_ = src[n*2-1]
	for i := range n {
		binary.BigEndian.PutUint16(dst[i*2:], scale12ToU16(binary.LittleEndian.Uint16(src[i*2:])))
	}
}

// packRGB12ToRGBA64OpaqueGeneric 纯Go将3个小端12位分量行无损缩放并打包为不透明大端RGBA64行
// 入参: dst 目标RGBA64行字节, r 红通道小端行, g 绿通道小端行, b 蓝通道小端行
func packRGB12ToRGBA64OpaqueGeneric(dst, r, g, b []byte) {
	n := len(r) >> 1
	if n == 0 {
		return
	}
	_ = dst[n*8-1]
	_ = r[n*2-1]
	_ = g[n*2-1]
	_ = b[n*2-1]
	for i := range n {
		so := i * 2
		do := i * 8
		binary.BigEndian.PutUint16(dst[do:], scale12ToU16(binary.LittleEndian.Uint16(r[so:])))
		binary.BigEndian.PutUint16(dst[do+2:], scale12ToU16(binary.LittleEndian.Uint16(g[so:])))
		binary.BigEndian.PutUint16(dst[do+4:], scale12ToU16(binary.LittleEndian.Uint16(b[so:])))
		dst[do+6], dst[do+7] = 0xff, 0xff
	}
}

// packRGBA12ToRGBA64Generic 纯Go将4个小端12位分量行无损缩放并打包为大端RGBA64行
// 入参: dst 目标RGBA64行字节, r 红通道小端行, g 绿通道小端行, b 蓝通道小端行, a 透明通道小端行
func packRGBA12ToRGBA64Generic(dst, r, g, b, a []byte) {
	n := len(r) >> 1
	if n == 0 {
		return
	}
	_ = dst[n*8-1]
	_ = r[n*2-1]
	_ = g[n*2-1]
	_ = b[n*2-1]
	_ = a[n*2-1]
	for i := range n {
		so := i * 2
		do := i * 8
		binary.BigEndian.PutUint16(dst[do:], scale12ToU16(binary.LittleEndian.Uint16(r[so:])))
		binary.BigEndian.PutUint16(dst[do+2:], scale12ToU16(binary.LittleEndian.Uint16(g[so:])))
		binary.BigEndian.PutUint16(dst[do+4:], scale12ToU16(binary.LittleEndian.Uint16(b[so:])))
		binary.BigEndian.PutUint16(dst[do+6:], scale12ToU16(binary.LittleEndian.Uint16(a[so:])))
	}
}

// iccMatrix3x3F64Generic 纯Go执行3x3 ICC线性矩阵行向量乘加，显式禁止FMA保证跨架构逐位一致
// 入参: dstR R输出, dstG G输出, dstB B输出, srcR R输入, srcG G输入, srcB B输入, mat 行优先3x3矩阵
func iccMatrix3x3F64Generic(dstR, dstG, dstB, srcR, srcG, srcB []float64, mat *[9]float64) {
	n := len(srcR)
	if n == 0 {
		return
	}
	_ = dstR[n-1]
	_ = dstG[n-1]
	_ = dstB[n-1]
	_ = srcG[n-1]
	_ = srcB[n-1]
	m00, m01, m02 := mat[0], mat[1], mat[2]
	m10, m11, m12 := mat[3], mat[4], mat[5]
	m20, m21, m22 := mat[6], mat[7], mat[8]
	for i := range n {
		lr, lg, lb := srcR[i], srcG[i], srcB[i]
		dstR[i] = (float64(m00*lr) + float64(m01*lg)) + float64(m02*lb)
		dstG[i] = (float64(m10*lr) + float64(m11*lg)) + float64(m12*lb)
		dstB[i] = (float64(m20*lr) + float64(m21*lg)) + float64(m22*lb)
	}
}

// ictForwardF32Generic 纯Go执行float32不可逆分量正变换，显式禁止FMA保证跨架构逐位一致
// 入参: r 红/亮度输出平面, g 绿/蓝差输出平面, b 蓝/红差输出平面
func ictForwardF32Generic(r, g, b []float32) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = g[n-1]
	_ = b[n-1]
	for i := range n {
		rv, gv, bv := r[i], g[i], b[i]
		r[i] = (float32(ictFwdYR32*rv) + float32(ictFwdYG32*gv)) + float32(ictFwdYB32*bv)
		g[i] = (float32(ictFwdCbR32*rv) - float32(ictFwdCbG32*gv)) + float32(ictFwdCbB32*bv)
		b[i] = (float32(ictFwdCrR32*rv) - float32(ictFwdCrG32*gv)) - float32(ictFwdCrB32*bv)
	}
}

// waveletRow97ForwardF32Tail 完成单行交错float32水平9/7正变换的尾对标量推进、边界收尾及高频回拷
// 入参: row 原位输出行, hiScratch 高频暂存缓冲, even 起点奇偶性, lowCount 低频样本数, highCount 高频样本数, srcOff 源起始偏移, dstLoOff 低频输出偏移, dstHiOff 高频输出偏移, mainPairs 主循环总对数, donePairs 已向量处理对数, state 4元素流水线状态
func waveletRow97ForwardF32Tail(row, hiScratch []float32, even, lowCount, highCount, srcOff, dstLoOff, dstHiOff, mainPairs, donePairs int, state *[4]float32) {
	prevE0, prevO1, prevE1, prevO2 := state[0], state[1], state[2], state[3]
	for t := donePairs; t < mainPairs; t++ {
		s := srcOff + t*2
		oIn, eIn := row[s], row[s+1]
		o1 := oIn + float32(liftAlpha32*(prevE0+eIn))
		e1 := prevE0 + float32(liftBeta32*(prevO1+o1))
		o2 := prevO1 + float32(liftGamma32*(prevE1+e1))
		e2 := prevE1 + float32(liftDelta32*(prevO2+o2))
		row[dstLoOff+t] = e2 * invLiftScale32
		hiScratch[dstHiOff+t] = prevO2 * liftScale32
		prevE0, prevO1, prevE1, prevO2 = eIn, o1, e1, o2
	}
	if (even == 0 && lowCount == highCount) || (even == 1 && highCount > lowCount) {
		o1Last := row[len(row)-1] + float32(liftAlpha32*(prevE0+prevE0))
		e1Last := prevE0 + float32(liftBeta32*(prevO1+o1Last))
		o2Prev := prevO1 + float32(liftGamma32*(prevE1+e1Last))
		e2Prev := prevE1 + float32(liftDelta32*(prevO2+o2Prev))
		o2Last := o1Last + float32(liftGamma32*(e1Last+e1Last))
		e2Last := e1Last + float32(liftDelta32*(o2Prev+o2Last))
		row[lowCount-2] = e2Prev * invLiftScale32
		row[lowCount-1] = e2Last * invLiftScale32
		hiScratch[highCount-3] = prevO2 * liftScale32
		hiScratch[highCount-2] = o2Prev * liftScale32
		hiScratch[highCount-1] = o2Last * liftScale32
	} else {
		e1Last := prevE0 + float32(liftBeta32*(prevO1+prevO1))
		o2Last := prevO1 + float32(liftGamma32*(prevE1+e1Last))
		e2Prev := prevE1 + float32(liftDelta32*(prevO2+o2Last))
		e2Last := e1Last + float32(liftDelta32*(o2Last+o2Last))
		row[lowCount-2] = e2Prev * invLiftScale32
		row[lowCount-1] = e2Last * invLiftScale32
		hiScratch[highCount-2] = prevO2 * liftScale32
		hiScratch[highCount-1] = o2Last * liftScale32
	}
	copy(row[lowCount:], hiScratch[:highCount])
}

// lift97ColFwdStepF32Generic 纯Go执行9/7 float32垂直正变换单步融合提升（显式禁止FMA）
// 入参: outLo 低频输出行, outHi 高频输出行, oSrc 奇源行, eSrc 偶源行, state 4行状态缓冲
func lift97ColFwdStepF32Generic(outLo, outHi, oSrc, eSrc []float32, state *[4 * 64]float32) {
	n := len(outLo)
	if n == 0 {
		return
	}
	_ = outHi[n-1]
	_ = oSrc[n-1]
	_ = eSrc[n-1]
	sE0 := state[0:n]
	sO1 := state[64 : 64+n]
	sE1 := state[128 : 128+n]
	sO2 := state[192 : 192+n]
	for i := range n {
		prevE0, prevO1, prevE1, prevO2 := sE0[i], sO1[i], sE1[i], sO2[i]
		eIn := eSrc[i]
		o1 := oSrc[i] + float32(liftAlpha32*(prevE0+eIn))
		e1 := prevE0 + float32(liftBeta32*(prevO1+o1))
		o2 := prevO1 + float32(liftGamma32*(prevE1+e1))
		e2 := prevE1 + float32(liftDelta32*(prevO2+o2))
		outLo[i] = e2 * invLiftScale32
		outHi[i] = prevO2 * liftScale32
		sE0[i], sO1[i], sE1[i], sO2[i] = eIn, o1, e1, o2
	}
}

// loadEncodeStripeI32Generic 纯Go将4行int32无损系数转置写入条带列优先幅度与符号列状态
// 入参: r0 第0行, r1 第1行, r2 第2行, r3 第3行, sCols 列打包状态切片, mStripe 条带列优先幅度切片, limit32 动态范围上限, needRates 是否累计初始失真
// 返回: uint32 条带幅度或掩码, float64 平方失真累加值, bool 是否写入负号位, bool 是否全部位于合法动态范围
func loadEncodeStripeI32Generic(r0, r1, r2, r3 []int32, sCols, mStripe []uint32, limit32 int32, needRates bool) (uint32, float64, bool, bool) {
	bw := len(sCols)
	if bw == 0 {
		return 0, 0, false, true
	}
	_ = r0[bw-1]
	_ = r1[bw-1]
	_ = r2[bw-1]
	_ = r3[bw-1]
	_ = mStripe[(bw<<2)-1]
	var stripeOr, negOr uint32
	var initBase float64
	for x := range bw {
		v0, v1, v2, v3 := r0[x], r1[x], r2[x], r3[x]
		if v0 <= -limit32 || v0 >= limit32 || v1 <= -limit32 || v1 >= limit32 || v2 <= -limit32 || v2 >= limit32 || v3 <= -limit32 || v3 >= limit32 {
			return 0, 0, false, false
		}
		var negMask uint32
		if v0 < 0 {
			negMask |= 1 << 9
			v0 = -v0
		}
		if v1 < 0 {
			negMask |= 1 << 10
			v1 = -v1
		}
		if v2 < 0 {
			negMask |= 1 << 11
			v2 = -v2
		}
		if v3 < 0 {
			negMask |= 1 << 12
			v3 = -v3
		}
		sCols[x] = negMask
		negOr |= negMask
		m0, m1, m2, m3 := uint32(v0), uint32(v1), uint32(v2), uint32(v3)
		mCol := x << 2
		mStripe[mCol] = m0
		mStripe[mCol+1] = m1
		mStripe[mCol+2] = m2
		mStripe[mCol+3] = m3
		stripeOr |= m0 | m1 | m2 | m3
		if needRates {
			d0, d1, d2, d3 := float64(m0), float64(m1), float64(m2), float64(m3)
			initBase += d0*d0 + d1*d1 + d2*d2 + d3*d3
		}
	}
	return stripeOr, initBase, negOr != 0, true
}

// loadEncodeStripeF32Generic 纯Go将4行float32子带系数量化并转置写入条带列优先幅度与符号列状态
// 入参: r0 第0行, r1 第1行, r2 第2行, r3 第3行, sCols 列打包状态切片, mStripe 条带列优先幅度切片, invScale 量化步长倒数, limitF 动态范围上限, needRates 是否累计初始失真
// 返回: uint32 条带幅度或掩码, float64 平方失真累加值, bool 是否写入负号位, bool 是否全部位于合法动态范围
func loadEncodeStripeF32Generic(r0, r1, r2, r3 []float32, sCols, mStripe []uint32, invScale, limitF float32, needRates bool) (uint32, float64, bool, bool) {
	bw := len(sCols)
	if bw == 0 {
		return 0, 0, false, true
	}
	_ = r0[bw-1]
	_ = r1[bw-1]
	_ = r2[bw-1]
	_ = r3[bw-1]
	_ = mStripe[(bw<<2)-1]
	var stripeOr, negOr uint32
	var initBase float64
	for x := range bw {
		q0 := r0[x] * invScale
		q1 := r1[x] * invScale
		q2 := r2[x] * invScale
		q3 := r3[x] * invScale
		if !(q0 > -limitF && q0 < limitF && q1 > -limitF && q1 < limitF && q2 > -limitF && q2 < limitF && q3 > -limitF && q3 < limitF) {
			return 0, 0, false, false
		}
		v0, v1, v2, v3 := int32(q0), int32(q1), int32(q2), int32(q3)
		var negMask uint32
		if v0 < 0 {
			negMask |= 1 << 9
			v0 = -v0
		}
		if v1 < 0 {
			negMask |= 1 << 10
			v1 = -v1
		}
		if v2 < 0 {
			negMask |= 1 << 11
			v2 = -v2
		}
		if v3 < 0 {
			negMask |= 1 << 12
			v3 = -v3
		}
		sCols[x] = negMask
		negOr |= negMask
		m0, m1, m2, m3 := uint32(v0), uint32(v1), uint32(v2), uint32(v3)
		mCol := x << 2
		mStripe[mCol] = m0
		mStripe[mCol+1] = m1
		mStripe[mCol+2] = m2
		mStripe[mCol+3] = m3
		stripeOr |= m0 | m1 | m2 | m3
		if needRates {
			d0, d1, d2, d3 := float64(m0), float64(m1), float64(m2), float64(m3)
			initBase += d0*d0 + d1*d1 + d2*d2 + d3*d3
		}
	}
	return stripeOr, initBase, negOr != 0, true
}

// loadEncodeStripeF64Generic 纯Go将4行float64子带系数精确除法量化并转置写入条带列优先幅度与符号列状态
// 入参: r0 第0行, r1 第1行, r2 第2行, r3 第3行, sCols 列打包状态切片, mStripe 条带列优先幅度切片, scale 量化步长, limitF 动态范围上限, needRates 是否累计初始失真
// 返回: uint32 条带幅度或掩码, float64 平方失真累加值, bool 是否写入负号位, bool 是否全部位于合法动态范围
func loadEncodeStripeF64Generic(r0, r1, r2, r3 []float64, sCols, mStripe []uint32, scale, limitF float64, needRates bool) (uint32, float64, bool, bool) {
	bw := len(sCols)
	if bw == 0 {
		return 0, 0, false, true
	}
	_ = r0[bw-1]
	_ = r1[bw-1]
	_ = r2[bw-1]
	_ = r3[bw-1]
	_ = mStripe[(bw<<2)-1]
	var stripeOr, negOr uint32
	var initBase float64
	for x := range bw {
		q0 := r0[x] / scale
		q1 := r1[x] / scale
		q2 := r2[x] / scale
		q3 := r3[x] / scale
		if !(q0 > -limitF && q0 < limitF && q1 > -limitF && q1 < limitF && q2 > -limitF && q2 < limitF && q3 > -limitF && q3 < limitF) {
			return 0, 0, false, false
		}
		v0, v1, v2, v3 := int32(q0), int32(q1), int32(q2), int32(q3)
		var negMask uint32
		if v0 < 0 {
			negMask |= 1 << 9
			v0 = -v0
		}
		if v1 < 0 {
			negMask |= 1 << 10
			v1 = -v1
		}
		if v2 < 0 {
			negMask |= 1 << 11
			v2 = -v2
		}
		if v3 < 0 {
			negMask |= 1 << 12
			v3 = -v3
		}
		sCols[x] = negMask
		negOr |= negMask
		m0, m1, m2, m3 := uint32(v0), uint32(v1), uint32(v2), uint32(v3)
		mCol := x << 2
		mStripe[mCol] = m0
		mStripe[mCol+1] = m1
		mStripe[mCol+2] = m2
		mStripe[mCol+3] = m3
		stripeOr |= m0 | m1 | m2 | m3
		if needRates {
			d0, d1, d2, d3 := float64(m0), float64(m1), float64(m2), float64(m3)
			initBase += d0*d0 + d1*d1 + d2*d2 + d3*d3
		}
	}
	return stripeOr, initBase, negOr != 0, true
}

// quantizeSRGBChunk255Generic 纯Go将线性sRGB浮点块批量精确量化为不透明小端RGBA像素
// 入参: dst 目标RGBA行字节, r R线性强度块, g G线性强度块, b B线性强度块
func quantizeSRGBChunk255Generic(dst []byte, r, g, b []float64) {
	n := len(r)
	if n == 0 {
		return
	}
	_ = dst[n*4-1]
	_ = g[n-1]
	_ = b[n-1]
	base := &srgb8Tables.base
	edge := &srgb8Tables.edge
	for i := range n {
		vr := r[i]
		var qr uint32
		if !(vr > 0) {
			qr = 0
		} else if vr >= 1 {
			qr = 255
		} else {
			qr = uint32(base[int(vr*4096)])
			if vr >= edge[qr] {
				qr++
			}
		}
		vg := g[i]
		var qg uint32
		if !(vg > 0) {
			qg = 0
		} else if vg >= 1 {
			qg = 255
		} else {
			qg = uint32(base[int(vg*4096)])
			if vg >= edge[qg] {
				qg++
			}
		}
		vb := b[i]
		var qb uint32
		if !(vb > 0) {
			qb = 0
		} else if vb >= 1 {
			qb = 255
		} else {
			qb = uint32(base[int(vb*4096)])
			if vb >= edge[qb] {
				qb++
			}
		}
		binary.LittleEndian.PutUint32(dst[i*4:], qr|qg<<8|qb<<16|0xff000000)
	}
}
