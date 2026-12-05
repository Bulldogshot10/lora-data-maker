package com.bulldogshot.loradatamaker.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val LightColors = lightColorScheme(
    primary = Color(0xFFB44825),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFFFDBCE),
    onPrimaryContainer = Color(0xFF3A0B00),
    secondary = Color(0xFF76584D),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFFFDBCE),
    onSecondaryContainer = Color(0xFF2B160E),
    tertiary = Color(0xFF665E2F),
    onTertiary = Color(0xFFFFFFFF),
    tertiaryContainer = Color(0xFFEEE3A9),
    onTertiaryContainer = Color(0xFF201C00),
    background = Color(0xFFFFF8F6),
    onBackground = Color(0xFF241A17),
    surface = Color(0xFFFFF8F6),
    onSurface = Color(0xFF241A17),
    surfaceVariant = Color(0xFFF4DED7),
    onSurfaceVariant = Color(0xFF53433E),
    outline = Color(0xFF85736D),
    outlineVariant = Color(0xFFD7C2BB),
    error = Color(0xFFBA1A1A),
)

private val DarkColors = darkColorScheme(
    primary = Color(0xFFFFB59B),
    onPrimary = Color(0xFF5E1600),
    primaryContainer = Color(0xFF852B0C),
    onPrimaryContainer = Color(0xFFFFDBCE),
    secondary = Color(0xFFE7BDB0),
    onSecondary = Color(0xFF442A22),
    secondaryContainer = Color(0xFF5D4037),
    onSecondaryContainer = Color(0xFFFFDBCE),
    tertiary = Color(0xFFD2C78F),
    onTertiary = Color(0xFF36310A),
    tertiaryContainer = Color(0xFF4D471D),
    onTertiaryContainer = Color(0xFFEEE3A9),
    background = Color(0xFF191210),
    onBackground = Color(0xFFF1DFD9),
    surface = Color(0xFF191210),
    onSurface = Color(0xFFF1DFD9),
    surfaceVariant = Color(0xFF51433E),
    onSurfaceVariant = Color(0xFFD7C2BB),
    outline = Color(0xFFA08D87),
    outlineVariant = Color(0xFF51433E),
    error = Color(0xFFFFB4AB),
)

@Composable
fun LdmTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit,
) {
    MaterialTheme(
        colorScheme = if (darkTheme) DarkColors else LightColors,
        content = content,
    )
}
