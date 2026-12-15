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

package j2kgo

import "encoding/binary"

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
	syccQ16CrR     int32   = 91881
	syccQ16CbG     int32   = -22553
	syccQ16CrG     int32   = -46802
	syccQ16CbB     int32   = 116130
	syccQ16Half    int32   = 32768
)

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
