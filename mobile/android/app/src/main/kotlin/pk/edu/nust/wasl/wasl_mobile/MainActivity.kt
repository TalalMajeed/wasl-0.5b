package pk.edu.nust.wasl.wasl_mobile

import io.flutter.FlutterInjector
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import io.flutter.plugin.common.StandardMethodCodec
import java.io.File
import java.io.IOException

class MainActivity : FlutterActivity() {
    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        val messenger = flutterEngine.dartExecutor.binaryMessenger
        val taskQueue = messenger.makeBackgroundTaskQueue()
        MethodChannel(messenger, "pk.edu.nust.wasl/model_files", StandardMethodCodec.INSTANCE, taskQueue)
            .setMethodCallHandler { call, result ->
                if (call.method != "stage") {
                    result.notImplemented()
                    return@setMethodCallHandler
                }
                val asset = call.arguments as? String
                if (asset == null) {
                    result.error("missing_asset", "Expected a bundled model asset.", null)
                    return@setMethodCallHandler
                }
                val key = FlutterInjector.instance().flutterLoader().getLookupKeyForAsset(asset)
                try {
                    result.success(stageModel(key, asset.substringAfterLast('/')).absolutePath)
                } catch (error: IOException) {
                    result.error("model_copy_failed", error.message, null)
                }
            }
    }

    private fun stageModel(assetKey: String, filename: String): File {
        val target = File(filesDir, filename)
        if (target.isFile) return target
        // Publish the model only after the copy finishes, so an interrupted launch can retry.
        val partial = File(filesDir, "$filename.part")
        try {
            assets.open(assetKey).use { input ->
                partial.outputStream().use { output -> input.copyTo(output, 256 * 1024) }
            }
            if (!partial.renameTo(target)) throw IOException("Cannot save the bundled model.")
        } finally {
            partial.delete()
        }
        return target
    }
}
