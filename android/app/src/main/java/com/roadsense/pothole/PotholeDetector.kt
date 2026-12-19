package com.roadsense.pothole

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.RectF
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class Detection(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val confidence: Float
)

class PotholeDetector(
    context: Context,
    modelAssetName: String = "pothole.onnx",
    private val inputSize: Int = 416
) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String

    private val letterboxBitmap = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
    private val letterboxCanvas = Canvas(letterboxBitmap)
    private val destRect = RectF()
    private val pixelBuffer = IntArray(inputSize * inputSize)
    private val inputBuffer = FloatBuffer.allocate(3 * inputSize * inputSize)

    init {
        val modelBytes = context.assets.open(modelAssetName).use { it.readBytes() }
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(modelBytes, options)
        inputName = session.inputNames.first()
    }

    @Synchronized
    fun detect(bitmap: Bitmap, confThreshold: Float, iouThreshold: Float = 0.45f): List<Detection> {
        val srcW = bitmap.width
        val srcH = bitmap.height
        if (srcW <= 0 || srcH <= 0) return emptyList()

        val scale = min(inputSize.toFloat() / srcW, inputSize.toFloat() / srcH)
        val newW = (srcW * scale).roundToInt()
        val newH = (srcH * scale).roundToInt()
        val padX = (inputSize - newW) / 2f
        val padY = (inputSize - newH) / 2f

        letterboxCanvas.drawColor(Color.rgb(114, 114, 114))
        destRect.set(padX, padY, padX + newW, padY + newH)
        letterboxCanvas.drawBitmap(bitmap, null, destRect, null)

        letterboxBitmap.getPixels(pixelBuffer, 0, inputSize, 0, 0, inputSize, inputSize)
        val planeSize = inputSize * inputSize
        val array = inputBuffer.array()
        for (i in 0 until planeSize) {
            val px = pixelBuffer[i]
            array[i] = ((px ushr 16) and 0xFF) / 255.0f
            array[planeSize + i] = ((px ushr 8) and 0xFF) / 255.0f
            array[planeSize * 2 + i] = (px and 0xFF) / 255.0f
        }
        inputBuffer.rewind()

        val shape = longArrayOf(1L, 3L, inputSize.toLong(), inputSize.toLong())
        val candidates = mutableListOf<Detection>()

        OnnxTensor.createTensor(env, inputBuffer, shape).use { inputTensor ->
            session.run(mapOf(inputName to inputTensor)).use { results ->
                val outputTensor = results[0] as OnnxTensor
                val outShape = outputTensor.info.shape
                val outBuf = outputTensor.floatBuffer

                if (outShape.size != 3) return emptyList()
                val transposed = outShape[1] < outShape[2] // [1, 5, N] vs [1, N, 5]
                val numFeatures = (if (transposed) outShape[1] else outShape[2]).toInt()
                val numBoxes = (if (transposed) outShape[2] else outShape[1]).toInt()
                if (numFeatures < 5) return emptyList()

                val invScaleW = 1f / (scale * srcW)
                val invScaleH = 1f / (scale * srcH)

                for (b in 0 until numBoxes) {
                    var bestScore = 0f
                    for (c in 4 until numFeatures) {
                        val s = if (transposed) outBuf.get(c * numBoxes + b) else outBuf.get(b * numFeatures + c)
                        if (s > bestScore) bestScore = s
                    }
                    if (bestScore < confThreshold) continue

                    val cx = if (transposed) outBuf.get(b) else outBuf.get(b * numFeatures)
                    val cy = if (transposed) outBuf.get(numBoxes + b) else outBuf.get(b * numFeatures + 1)
                    val w = if (transposed) outBuf.get(2 * numBoxes + b) else outBuf.get(b * numFeatures + 2)
                    val h = if (transposed) outBuf.get(3 * numBoxes + b) else outBuf.get(b * numFeatures + 3)

                    val x1 = (((cx - w * 0.5f) - padX) * invScaleW).coerceIn(0f, 1f)
                    val y1 = (((cy - h * 0.5f) - padY) * invScaleH).coerceIn(0f, 1f)
                    val x2 = (((cx + w * 0.5f) - padX) * invScaleW).coerceIn(0f, 1f)
                    val y2 = (((cy + h * 0.5f) - padY) * invScaleH).coerceIn(0f, 1f)

                    if (x2 > x1 && y2 > y1) {
                        candidates.add(Detection(x1, y1, x2, y2, bestScore))
                    }
                }
            }
        }

        return nonMaxSuppression(candidates, iouThreshold)
    }

    private fun nonMaxSuppression(items: MutableList<Detection>, iouThreshold: Float): List<Detection> {
        if (items.isEmpty()) return emptyList()
        items.sortByDescending { it.confidence }
        val kept = mutableListOf<Detection>()
        val suppressed = BooleanArray(items.size)

        for (i in items.indices) {
            if (suppressed[i]) continue
            val a = items[i]
            kept.add(a)
            for (j in (i + 1) until items.size) {
                if (!suppressed[j] && iou(a, items[j]) > iouThreshold) {
                    suppressed[j] = true
                }
            }
        }
        return kept
    }

    private fun iou(a: Detection, b: Detection): Float {
        val ix1 = max(a.x1, b.x1)
        val iy1 = max(a.y1, b.y1)
        val ix2 = min(a.x2, b.x2)
        val iy2 = min(a.y2, b.y2)
        val inter = max(0f, ix2 - ix1) * max(0f, iy2 - iy1)
        val areaA = (a.x2 - a.x1) * (a.y2 - a.y1)
        val areaB = (b.x2 - b.x1) * (b.y2 - b.y1)
        val union = areaA + areaB - inter
        return if (union > 0f) inter / union else 0f
    }

    override fun close() {
        session.close()
    }
}
