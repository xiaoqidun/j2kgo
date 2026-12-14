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

//go:build amd64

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

// lift53FwdPredictI32AVX2 使用AVX2处理8对齐长度的5/3正变换奇位预测行
//
//go:noescape
func lift53FwdPredictI32AVX2(dst, a, b *int32, n int)

// lift53FwdUpdateI32AVX2 使用AVX2处理8对齐长度的5/3正变换偶位更新行
//
//go:noescape
func lift53FwdUpdateI32AVX2(dst, a, b *int32, n int)

// scaleCopyF32AVX2 使用AVX2处理8对齐长度的float32行缩放复制
//
//go:noescape
func scaleCopyF32AVX2(dst, src *float32, n int, factor float32)

// lift97F32AVX2 使用AVX2处理8对齐长度的float32 9/7垂直提升行
//
//go:noescape
func lift97F32AVX2(dst, a, b *float32, n int, factor float32)

// scaleCopyF64AVX2 使用AVX2处理4对齐长度的float64行缩放复制
//
//go:noescape
func scaleCopyF64AVX2(dst, src *float64, n int, factor float64)

// lift97F64AVX2 使用AVX2处理4对齐长度的float64 9/7垂直提升行
//
//go:noescape
func lift97F64AVX2(dst, a, b *float64, n int, factor float64)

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

// packRGBI32ToRGBAOpaqueAVX2 使用AVX2处理8对齐长度的int32 RGB到不透明RGBA打包
//
//go:noescape
func packRGBI32ToRGBAOpaqueAVX2(dst *byte, rp, gp, bp *int32, n int)

// packRGBF32ToRGBAOpaqueAVX2 使用AVX2处理8对齐长度的float32 RGB到不透明RGBA打包
//
//go:noescape
func packRGBF32ToRGBAOpaqueAVX2(dst *byte, rp, gp, bp *float32, n int)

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

// simdLift53FwdPredictRowI32 优先通过AVX2执行单行5/3垂直正变换奇位预测，不足8元素部分回退纯Go
// 入参: dst 目标奇位行, a 上相邻偶位行, b 下相邻偶位行
func simdLift53FwdPredictRowI32(dst, a, b []int32) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = a[n-1]
	_ = b[n-1]
	if simdHasAVX2 && n >= 8 {
		n8 := n &^ 7
		lift53FwdPredictI32AVX2(&dst[0], &a[0], &b[0], n8)
		if n8 < n {
			lift53FwdPredictRowGeneric(dst[n8:], a[n8:], b[n8:])
		}
		return
	}
	lift53FwdPredictRowGeneric(dst, a, b)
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
