package com.bulldogshot.loradatamaker

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 400)
        }
        setContent {
            MaterialTheme {
                MainScreen()
            }
        }
    }
}

@Composable
private fun MainScreen() {
    val context = LocalContext.current
    val status by BackendState.status.collectAsState()

    if (status.phase == BackendPhase.Running) {
        WebUiScreen(onStop = {
            val intent = Intent(context, BackendService::class.java).setAction(BackendService.ACTION_STOP)
            context.startService(intent)
        })
        return
    }

    Surface(modifier = Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 22.dp, vertical = 28.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Text("LORA / DATA MAKER", fontSize = 12.sp, fontWeight = FontWeight.Bold)
            Text("Android dataset workstation", fontSize = 26.sp, fontWeight = FontWeight.Bold)
            Text(
                "A private Debian Linux environment runs inside this APK. No Termux installation is used.",
                style = MaterialTheme.typography.bodyMedium,
            )
            Surface(
                modifier = Modifier.fillMaxWidth(),
                tonalElevation = 2.dp,
                shape = MaterialTheme.shapes.large,
            ) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(status.phase.name.uppercase(), fontWeight = FontWeight.Bold)
                    Text(status.message, style = MaterialTheme.typography.bodyMedium)
                    status.error?.let {
                        Text(it, color = MaterialTheme.colorScheme.error)
                    }
                }
            }

            when (status.phase) {
                BackendPhase.Missing, BackendPhase.Failed -> {
                    Button(
                        onClick = {
                            BackendState.clearLogs()
                            val intent = Intent(context, BackendService::class.java)
                                .setAction(BackendService.ACTION_INSTALL)
                            ContextCompat.startForegroundService(context, intent)
                        },
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text("Install Debian + backend")
                    }
                    Text(
                        "First setup downloads Debian and Python packages. The Debian filesystem, datasets, models, credentials, and browser profiles stay in this app's private storage.",
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
                BackendPhase.Ready -> {
                    Button(
                        onClick = {
                            val intent = Intent(context, BackendService::class.java)
                                .setAction(BackendService.ACTION_START)
                            ContextCompat.startForegroundService(context, intent)
                        },
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text("Start local backend")
                    }
                }
                BackendPhase.Installing, BackendPhase.Starting -> {
                    Text("The setup process is active. Keep the app installed and allow its foreground notification.")
                    OutlinedButton(
                        onClick = {
                            val intent = Intent(context, BackendService::class.java)
                                .setAction(BackendService.ACTION_STOP)
                            context.startService(intent)
                        },
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text("Cancel setup")
                    }
                }
                BackendPhase.Stopping, BackendPhase.Checking -> {
                    Text("The setup process is active. Keep the app installed and allow its foreground notification.")
                }
                BackendPhase.Running -> Unit
            }

            if (status.logs.isNotEmpty()) {
                Text("SETUP LOG", fontWeight = FontWeight.Bold, fontSize = 12.sp)
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    color = MaterialTheme.colorScheme.surfaceVariant,
                    shape = MaterialTheme.shapes.medium,
                ) {
                    Text(
                        status.logs.takeLast(100).joinToString("\n"),
                        modifier = Modifier.padding(12.dp),
                        fontSize = 10.sp,
                    )
                }
            }

            if (status.phase == BackendPhase.Failed || status.logs.isNotEmpty()) {
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    OutlinedButton(onClick = { BackendState.clearLogs() }) { Text("Clear log") }
                    OutlinedButton(onClick = {
                        val app = context.applicationContext as LoraDataMakerApplication
                        BackendState.initialize(app.runtime.isReady())
                    }) { Text("Recheck") }
                }
            }
            Spacer(Modifier.height(10.dp))
            Text(
                "CPU-only Debian PRoot • arm64 • localhost-only WebUI",
                style = MaterialTheme.typography.labelSmall,
            )
        }
    }
}
