package br.ufal.petseg

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.util.Log
import kotlin.math.max
import android.os.Bundle
import android.provider.MediaStore
import android.widget.Toast
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import br.ufal.petseg.databinding.ActivityMainBinding
import java.io.File
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "PetSegApp"
        /** Fotos de celular costumam ter 4000+ px; reduzir evita OOM e bitmap HARDWARE. */
        private const val MAX_LOAD_DIMENSION = 1024
    }

    private lateinit var binding: ActivityMainBinding
    private lateinit var segmenter: PetSegmentationHelper
    private val executor = Executors.newSingleThreadExecutor()

    private var selectedBitmap: Bitmap? = null
    private var cameraPhotoUri: Uri? = null

    private val pickImageLauncher = registerForActivityResult(
        ActivityResultContracts.PickVisualMedia(),
    ) { uri ->
        if (uri != null) {
            loadBitmapFromUri(uri)
        }
    }

    private val takePhotoLauncher = registerForActivityResult(
        ActivityResultContracts.TakePicture(),
    ) { success ->
        if (success) {
            cameraPhotoUri?.let { loadBitmapFromUri(it) }
        }
    }

    private val requestPermissionsLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions(),
    ) { results ->
        if (results.values.all { it }) {
            Toast.makeText(this, R.string.status_ready, Toast.LENGTH_SHORT).show()
        } else {
            Toast.makeText(this, R.string.permission_denied, Toast.LENGTH_LONG).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        try {
            segmenter = PetSegmentationHelper(this)
        } catch (e: Exception) {
            Toast.makeText(this, R.string.model_error, Toast.LENGTH_LONG).show()
            finish()
            return
        }

        ensurePermissions()

        binding.pickImageButton.setOnClickListener {
            pickImageLauncher.launch(
                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly),
            )
        }

        binding.takePhotoButton.setOnClickListener {
            if (!hasCameraPermission()) {
                requestPermissionsLauncher.launch(arrayOf(Manifest.permission.CAMERA))
                return@setOnClickListener
            }
            launchCamera()
        }

        binding.inferButton.setOnClickListener {
            runInference()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        if (::segmenter.isInitialized) {
            segmenter.close()
        }
        executor.shutdownNow()
        selectedBitmap?.recycle()
    }

    private fun ensurePermissions() {
        val needed = mutableListOf<String>()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            if (!hasPermission(Manifest.permission.READ_MEDIA_IMAGES)) {
                needed += Manifest.permission.READ_MEDIA_IMAGES
            }
        } else if (!hasPermission(Manifest.permission.READ_EXTERNAL_STORAGE)) {
            needed += Manifest.permission.READ_EXTERNAL_STORAGE
        }
        if (needed.isNotEmpty()) {
            requestPermissionsLauncher.launch(needed.toTypedArray())
        }
    }

    private fun hasPermission(permission: String): Boolean {
        return ContextCompat.checkSelfPermission(this, permission) ==
            PackageManager.PERMISSION_GRANTED
    }

    private fun hasCameraPermission(): Boolean {
        return hasPermission(Manifest.permission.CAMERA)
    }

    private fun launchCamera() {
        val photoFile = File(cacheDir, "capture_${System.currentTimeMillis()}.jpg")
        cameraPhotoUri = FileProvider.getUriForFile(
            this,
            "${applicationContext.packageName}.fileprovider",
            photoFile,
        )
        takePhotoLauncher.launch(cameraPhotoUri)
    }

    private fun loadBitmapFromUri(uri: Uri) {
        try {
            val decoded = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                val source = ImageDecoder.createSource(contentResolver, uri)
                ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                    decoder.isMutableRequired = false
                    val longestSide = max(info.size.width, info.size.height)
                    if (longestSide > MAX_LOAD_DIMENSION) {
                        val scale = MAX_LOAD_DIMENSION.toFloat() / longestSide
                        decoder.setTargetSize(
                            (info.size.width * scale).toInt().coerceAtLeast(1),
                            (info.size.height * scale).toInt().coerceAtLeast(1),
                        )
                    }
                }
            } else {
                @Suppress("DEPRECATION")
                MediaStore.Images.Media.getBitmap(contentResolver, uri)
            }

            val bitmap = toSoftwareBitmap(decoded)
            if (decoded !== bitmap) {
                decoded.recycle()
            }

            selectedBitmap?.recycle()
            selectedBitmap = bitmap
            binding.originalImageView.setImageBitmap(bitmap)
            binding.overlayImageView.setImageDrawable(null)
            binding.inferButton.isEnabled = true
            binding.statusText.setText(R.string.status_ready)
        } catch (e: Exception) {
            Toast.makeText(this, e.message ?: "Erro ao carregar imagem", Toast.LENGTH_LONG).show()
        }
    }

    private fun runInference() {
        val bitmap = selectedBitmap
        if (bitmap == null) {
            Toast.makeText(this, R.string.no_image, Toast.LENGTH_SHORT).show()
            return
        }

        binding.inferButton.isEnabled = false
        binding.pickImageButton.isEnabled = false
        binding.takePhotoButton.isEnabled = false
        binding.statusText.setText(R.string.status_running)

        executor.execute {
            try {
                val result = segmenter.segment(bitmap)
                runOnUiThread {
                    binding.overlayImageView.setImageBitmap(result.overlayBitmap)
                    binding.statusText.text = getString(
                        R.string.status_done,
                        result.inferenceTimeMs,
                    )
                    binding.inferButton.isEnabled = true
                    binding.pickImageButton.isEnabled = true
                    binding.takePhotoButton.isEnabled = true
                }
            } catch (e: Exception) {
                Log.e(TAG, "Inferência falhou", e)
                runOnUiThread {
                    Toast.makeText(
                        this,
                        getString(R.string.inference_error, e.message ?: e.javaClass.simpleName),
                        Toast.LENGTH_LONG,
                    ).show()
                    binding.statusText.setText(R.string.status_ready)
                    binding.inferButton.isEnabled = true
                    binding.pickImageButton.isEnabled = true
                    binding.takePhotoButton.isEnabled = true
                }
            }
        }
    }

    /** Bitmap HARDWARE (galeria/câmera) não suporta getPixel/copy — converte para ARGB software. */
    private fun toSoftwareBitmap(bitmap: Bitmap): Bitmap {
        if (bitmap.config != Bitmap.Config.HARDWARE) {
            return bitmap
        }
        return bitmap.copy(Bitmap.Config.ARGB_8888, false)
    }
}
