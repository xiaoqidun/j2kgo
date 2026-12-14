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

// lift53FwdPredictRowGeneric 纯Go执行单行5/3垂直正变换奇位预测步骤
// 入参: dst 目标奇位行, a 上相邻偶位行, b 下相邻偶位行
func lift53FwdPredictRowGeneric(dst, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = b[n-1]
	for i := range n {
		dst[i] -= (a[i] + b[i]) >> 1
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
