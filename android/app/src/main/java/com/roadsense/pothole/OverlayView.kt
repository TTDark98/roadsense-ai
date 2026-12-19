package com.roadsense.pothole

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import kotlin.math.max
import kotlin.math.min

class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    private var detections: List<Detection> = emptyList()
    private var sourceWidth: Int = 1
    private var sourceHeight: Int = 1

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(42, 255, 69, 58)
        style = Paint.Style.FILL
    }

    private val thinBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(145, 255, 179, 0)
        style = Paint.Style.STROKE
        strokeWidth = 2.5f
    }

    private val bracketPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#FF453A")
        style = Paint.Style.STROKE
        strokeWidth = 8f
        strokeCap = Paint.Cap.ROUND
    }

    private val reticlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(72, 255, 255, 255)
        style = Paint.Style.STROKE
        strokeWidth = 3f
        strokeCap = Paint.Cap.ROUND
    }

    private val labelBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#E6FF453A")
        style = Paint.Style.FILL
    }

    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 34f
        isFakeBoldText = true
    }

    private val rect = RectF()
    private val labelBgRect = RectF()

    fun setDetections(items: List<Detection>, srcWidth: Int, srcHeight: Int) {
        detections = items
        sourceWidth = max(1, srcWidth)
        sourceHeight = max(1, srcHeight)
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (width == 0 || height == 0) return

        drawScannerReticles(canvas)
        if (detections.isEmpty()) return

        val scale = max(width.toFloat() / sourceWidth, height.toFloat() / sourceHeight)
        val drawnWidth = sourceWidth * scale
        val drawnHeight = sourceHeight * scale
        val offsetX = (width - drawnWidth) / 2f
        val offsetY = (height - drawnHeight) / 2f

        for (det in detections) {
            val left = det.x1 * drawnWidth + offsetX
            val top = det.y1 * drawnHeight + offsetY
            val right = det.x2 * drawnWidth + offsetX
            val bottom = det.y2 * drawnHeight + offsetY

            rect.set(left, top, right, bottom)
            canvas.drawRoundRect(rect, 14f, 14f, fillPaint)
            canvas.drawRoundRect(rect, 14f, 14f, thinBorderPaint)
            drawCornerBrackets(canvas, left, top, right, bottom)

            val label = "POTHOLE • ${(det.confidence * 100).toInt()}%"
            val textWidth = textPaint.measureText(label)
            val textHeight = textPaint.fontMetrics.let { it.descent - it.ascent }
            val padX = 16f
            val padY = 8f
            val pillW = textWidth + padX * 2
            val pillH = textHeight + padY * 2

            val clampedLeft = left.coerceIn(12f, max(12f, width - pillW - 12f))
            val labelTop = (top - pillH - 6f).coerceAtLeast(12f)

            labelBgRect.set(clampedLeft, labelTop, clampedLeft + pillW, labelTop + pillH)
            canvas.drawRoundRect(labelBgRect, 12f, 12f, labelBgPaint)
            canvas.drawText(
                label,
                clampedLeft + padX,
                labelTop + padY - textPaint.fontMetrics.ascent,
                textPaint
            )
        }
    }

    private fun drawScannerReticles(canvas: Canvas) {
        val marginX = width * 0.08f
        val topY = height * 0.24f
        val bottomY = height * 0.72f
        val len = 28f

        // Top-left & top-right subtle road scanner guides
        canvas.drawLine(marginX, topY, marginX + len, topY, reticlePaint)
        canvas.drawLine(marginX, topY, marginX, topY + len, reticlePaint)
        canvas.drawLine(width - marginX, topY, width - marginX - len, topY, reticlePaint)
        canvas.drawLine(width - marginX, topY, width - marginX, topY + len, reticlePaint)

        // Bottom-left & bottom-right
        canvas.drawLine(marginX, bottomY, marginX + len, bottomY, reticlePaint)
        canvas.drawLine(marginX, bottomY, marginX, bottomY - len, reticlePaint)
        canvas.drawLine(width - marginX, bottomY, width - marginX - len, bottomY, reticlePaint)
        canvas.drawLine(width - marginX, bottomY, width - marginX, bottomY - len, reticlePaint)
    }

    private fun drawCornerBrackets(
        canvas: Canvas,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float
    ) {
        val corner = min(34f, min((right - left) * 0.28f, (bottom - top) * 0.28f)).coerceAtLeast(12f)

        // Top-left
        canvas.drawLine(left, top, left + corner, top, bracketPaint)
        canvas.drawLine(left, top, left, top + corner, bracketPaint)
        // Top-right
        canvas.drawLine(right, top, right - corner, top, bracketPaint)
        canvas.drawLine(right, top, right, top + corner, bracketPaint)
        // Bottom-left
        canvas.drawLine(left, bottom, left + corner, bottom, bracketPaint)
        canvas.drawLine(left, bottom, left, bottom - corner, bracketPaint)
        // Bottom-right
        canvas.drawLine(right, bottom, right - corner, bottom, bracketPaint)
        canvas.drawLine(right, bottom, right, bottom - corner, bracketPaint)
    }
}
