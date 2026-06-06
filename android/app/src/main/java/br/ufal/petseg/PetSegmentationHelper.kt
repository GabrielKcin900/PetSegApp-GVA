package br.ufal.petseg

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.os.SystemClock
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * Inferência TFLite FP32 para segmentação binária pet/fundo.
 * Input: [1, 256, 256, 3] NHWC float32 (normalização ImageNet).
 * Output: [1, 256, 256, 2] logits → argmax.
 */
class PetSegmentationHelper(context: Context) : AutoCloseable {

    data class Result(
        val maskBitmap: Bitmap,
        val overlayBitmap: Bitmap,
        val inferenceTimeMs: Long,
    )

    private val interpreter: Interpreter

    init {
        val options = Interpreter.Options().apply { setNumThreads(4) }
        interpreter = Interpreter(loadModelFile(context), options)
    }

    fun segment(source: Bitmap): Result {
        val start = SystemClock.elapsedRealtime()

        val inputBitmap = if (source.config == Bitmap.Config.HARDWARE) {
            source.copy(Bitmap.Config.ARGB_8888, false)
        } else {
            source
        }
        val displayBitmap = inputBitmap.copy(Bitmap.Config.ARGB_8888, true)
        if (inputBitmap !== source && inputBitmap !== displayBitmap) {
            inputBitmap.recycle()
        }
        val resized = Bitmap.createScaledBitmap(displayBitmap, INPUT_SIZE, INPUT_SIZE, true)

        val input = Array(1) { Array(INPUT_SIZE) { Array(INPUT_SIZE) { FloatArray(3) } } }
        for (y in 0 until INPUT_SIZE) {
            for (x in 0 until INPUT_SIZE) {
                val pixel = resized.getPixel(x, y)
                input[0][y][x][0] = normalize(Color.red(pixel), MEAN[0], STD[0])
                input[0][y][x][1] = normalize(Color.green(pixel), MEAN[1], STD[1])
                input[0][y][x][2] = normalize(Color.blue(pixel), MEAN[2], STD[2])
            }
        }

        if (resized !== displayBitmap) {
            resized.recycle()
        }

        val output = Array(1) { Array(INPUT_SIZE) { Array(INPUT_SIZE) { FloatArray(NUM_CLASSES) } } }
        interpreter.run(input, output)

        val maskSmall = Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)
        val maskPixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        var index = 0
        for (y in 0 until INPUT_SIZE) {
            for (x in 0 until INPUT_SIZE) {
                val logits = output[0][y][x]
                val isPet = logits[1] > logits[0]
                maskPixels[index++] = if (isPet) Color.WHITE else Color.BLACK
            }
        }
        maskSmall.setPixels(maskPixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)

        val maskFull = Bitmap.createScaledBitmap(
            maskSmall,
            displayBitmap.width,
            displayBitmap.height,
            false,
        )
        maskSmall.recycle()

        val overlay = displayBitmap.copy(Bitmap.Config.ARGB_8888, true)
        val overlayColor = Color.argb(OVERLAY_ALPHA, PET_R, PET_G, PET_B)
        val width = displayBitmap.width
        val height = displayBitmap.height
        val pixelCount = width * height
        val overlayPixels = IntArray(pixelCount)
        val fullMaskPixels = IntArray(pixelCount)
        overlay.getPixels(overlayPixels, 0, width, 0, 0, width, height)
        maskFull.getPixels(fullMaskPixels, 0, width, 0, 0, width, height)

        for (i in 0 until pixelCount) {
            if (Color.red(fullMaskPixels[i]) > 128) {
                overlayPixels[i] = blend(overlayPixels[i], overlayColor)
            }
        }
        overlay.setPixels(overlayPixels, 0, width, 0, 0, width, height)

        val elapsed = SystemClock.elapsedRealtime() - start
        return Result(maskFull, overlay, elapsed)
    }

    override fun close() {
        interpreter.close()
    }

    private fun normalize(channel: Int, mean: Float, std: Float): Float {
        return ((channel / 255.0f) - mean) / std
    }

    private fun blend(base: Int, overlay: Int): Int {
        val alpha = Color.alpha(overlay) / 255f
        val inv = 1f - alpha
        val r = (Color.red(base) * inv + Color.red(overlay) * alpha).toInt().coerceIn(0, 255)
        val g = (Color.green(base) * inv + Color.green(overlay) * alpha).toInt().coerceIn(0, 255)
        val b = (Color.blue(base) * inv + Color.blue(overlay) * alpha).toInt().coerceIn(0, 255)
        return Color.rgb(r, g, b)
    }

    companion object {
        private const val MODEL_FILE = "petseg_fp32.tflite"
        private const val INPUT_SIZE = 256
        private const val NUM_CLASSES = 2
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
        private const val OVERLAY_ALPHA = 128
        private const val PET_R = 0
        private const val PET_G = 255
        private const val PET_B = 200

        private fun loadModelFile(context: Context): MappedByteBuffer {
            context.assets.openFd(MODEL_FILE).use { fd ->
                FileInputStream(fd.fileDescriptor).channel.use { channel ->
                    return channel.map(
                        FileChannel.MapMode.READ_ONLY,
                        fd.startOffset,
                        fd.declaredLength,
                    )
                }
            }
        }
    }
}
