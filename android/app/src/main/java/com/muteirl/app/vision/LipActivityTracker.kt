package com.muteirl.app.vision

import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceContour
import com.google.mlkit.vision.face.FaceLandmark
import kotlin.math.abs
import kotlin.math.max

class LipActivityTracker {

    data class FaceSnapshot(
        val trackingId: Int,
        val boxLeft: Float,
        val boxTop: Float,
        val boxRight: Float,
        val boxBottom: Float,
        val lipAperture: Float,
        val lipMotion: Float,
        val isTalking: Boolean,
    )

    enum class GateState {
        NO_TARGET_FACE,
        TARGET_ALONE,
        OTHER_TALKING,
        TARGET_QUIET,
    }

    data class FrameReport(
        val imageWidth: Int,
        val imageHeight: Int,
        val faces: List<FaceSnapshot>,
        val gateState: GateState,
    )

    private val prevApertureById = HashMap<Int, Float>()
    private val smoothMotionById = HashMap<Int, Float>()
    private var lastTargetSeenMs = 0L

    fun processFaces(
        faces: List<Face>,
        imgWidth: Int,
        imgHeight: Int,
        selectedTrackingId: Int?,
        nowMs: Long = System.currentTimeMillis(),
    ): FrameReport {
        val snapshots = ArrayList<FaceSnapshot>(faces.size)
        val activeIds = HashSet<Int>()

        for (face in faces) {
            val id = face.trackingId ?: continue
            activeIds.add(id)
            val ap = computeLipAperture(face)
            val prev = prevApertureById[id] ?: ap
            val delta = abs(ap - prev)
            prevApertureById[id] = ap

            val prevSmooth = smoothMotionById[id] ?: 0f
            val smooth = prevSmooth * 0.55f + delta * 0.45f
            smoothMotionById[id] = smooth

            // Either active lip motion or clearly open mouth during speech
            val talking = (smooth > 0.0045f) || (ap > 0.032f && delta > 0.002f)

            val b = face.boundingBox
            snapshots.add(
                FaceSnapshot(
                    trackingId = id,
                    boxLeft = b.left.toFloat(),
                    boxTop = b.top.toFloat(),
                    boxRight = b.right.toFloat(),
                    boxBottom = b.bottom.toFloat(),
                    lipAperture = ap,
                    lipMotion = smooth,
                    isTalking = talking,
                )
            )
        }

        // Clean stale IDs
        prevApertureById.keys.retainAll(activeIds)
        smoothMotionById.keys.retainAll(activeIds)

        val target = snapshots.firstOrNull { it.trackingId == selectedTrackingId }
        if (target != null) {
            lastTargetSeenMs = nowMs
        }

        val gateState = when {
            selectedTrackingId == null || target == null -> GateState.NO_TARGET_FACE
            snapshots.any { it.trackingId != selectedTrackingId && it.isTalking } -> GateState.OTHER_TALKING
            target.isTalking -> GateState.TARGET_ALONE
            else -> GateState.TARGET_QUIET
        }

        return FrameReport(imgWidth, imgHeight, snapshots, gateState)
    }

    fun reset() {
        prevApertureById.clear()
        smoothMotionById.clear()
        lastTargetSeenMs = 0L
    }

    private fun computeLipAperture(face: Face): Float {
        val faceH = max(1f, face.boundingBox.height().toFloat())
        val upper = face.getContour(FaceContour.UPPER_LIP_BOTTOM)?.points
        val lower = face.getContour(FaceContour.LOWER_LIP_TOP)?.points
        if (!upper.isNullOrEmpty() && !lower.isNullOrEmpty()) {
            val uMid = upper[upper.size / 2]
            val lMid = lower[lower.size / 2]
            return abs(lMid.y - uMid.y) / faceH
        }
        val mBot = face.getLandmark(FaceLandmark.MOUTH_BOTTOM)?.position
        val mLeft = face.getLandmark(FaceLandmark.MOUTH_LEFT)?.position
        val mRight = face.getLandmark(FaceLandmark.MOUTH_RIGHT)?.position
        if (mBot != null && mLeft != null && mRight != null) {
            val midY = (mLeft.y + mRight.y) * 0.5f
            return abs(mBot.y - midY) / faceH
        }
        return 0f
    }
}
