package com.muteirl.app.vision

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import kotlin.math.max

class FaceOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    private var faces: List<LipActivityTracker.FaceSnapshot> = emptyList()
    private var imgW: Int = 1
    private var imgH: Int = 1
    private var mirrorX: Boolean = false
    private var selectedId: Int? = null
    var onFaceSelected: ((Int) -> Unit)? = null

    private val boxUnselected = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#94A3B8")
        style = Paint.Style.STROKE
        strokeWidth = 4f
    }
    private val boxSelected = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#14B8A6")
        style = Paint.Style.STROKE
        strokeWidth = 7f
    }
    private val boxTalking = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#F59E0B")
        style = Paint.Style.STROKE
        strokeWidth = 6f
    }
    private val labelBg = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#CC0F172A")
        style = Paint.Style.FILL
    }
    private val labelText = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 32f
        isFakeBoldText = true
    }

    fun update(
        report: LipActivityTracker.FrameReport,
        isFrontCamera: Boolean,
        selectedTrackingId: Int?,
    ) {
        faces = report.faces
        imgW = max(1, report.imageWidth)
        imgH = max(1, report.imageHeight)
        mirrorX = isFrontCamera
        selectedId = selectedTrackingId
        postInvalidate()
    }

    fun clear() {
        faces = emptyList()
        selectedId = null
        postInvalidate()
    }

    private fun mapRect(f: LipActivityTracker.FaceSnapshot): RectF {
        // PreviewView FILL_CENTER scaling
        val scale = max(width.toFloat() / imgW, height.toFloat() / imgH)
        val dx = (width - imgW * scale) * 0.5f
        val dy = (height - imgH * scale) * 0.5f

        var left = f.boxLeft * scale + dx
        var right = f.boxRight * scale + dx
        if (mirrorX) {
            val l = width - right
            val r = width - left
            left = l
            right = r
        }
        val top = f.boxTop * scale + dy
        val bottom = f.boxBottom * scale + dy
        return RectF(left, top, right, bottom)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        for (f in faces) {
            val rect = mapRect(f)
            val isSel = (f.trackingId == selectedId)
            val paint = when {
                isSel -> boxSelected
                f.isTalking -> boxTalking
                else -> boxUnselected
            }
            canvas.drawRoundRect(rect, 22f, 22f, paint)

            val tag = when {
                isSel && f.isTalking -> "TARGET • SPEAKING"
                isSel -> "TARGET • QUIET"
                f.isTalking -> "OTHER • SPEAKING"
                else -> "TAP TO LOCK"
            }
            val tw = labelText.measureText(tag)
            val ly = max(44f, rect.top - 12f)
            canvas.drawRoundRect(rect.left, ly - 36f, rect.left + tw + 24f, ly + 8f, 12f, 12f, labelBg)
            canvas.drawText(tag, rect.left + 12f, ly - 4f, labelText)
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (event.action == MotionEvent.ACTION_DOWN && faces.isNotEmpty()) {
            val tx = event.x
            val ty = event.y
            var best: LipActivityTracker.FaceSnapshot? = null
            var bestDist = Float.MAX_VALUE
            for (f in faces) {
                val r = mapRect(f)
                if (r.contains(tx, ty)) {
                    best = f
                    break
                }
                val cx = r.centerX()
                val cy = r.centerY()
                val d = (cx - tx) * (cx - tx) + (cy - ty) * (cy - ty)
                if (d < bestDist) {
                    bestDist = d
                    best = f
                }
            }
            best?.let {
                selectedId = it.trackingId
                onFaceSelected?.invoke(it.trackingId)
                invalidate()
                return true
            }
        }
        return super.onTouchEvent(event)
    }
}
