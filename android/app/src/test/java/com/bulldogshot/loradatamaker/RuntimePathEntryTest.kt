package com.bulldogshot.loradatamaker

import java.nio.file.Files
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RuntimePathEntryTest {
    @Test
    fun detectsGuestSymlinkWithoutFollowingItOnAndroidHost() {
        val directory = Files.createTempDirectory("ldm-rootfs-link-test")
        val python = directory.resolve("python")
        try {
            Files.createSymbolicLink(python, directory.resolve("guest-python-target"))
            assertTrue(pathEntryExistsWithoutFollowingLinks(python.toFile()))
            assertFalse(python.toFile().isFile)
        } finally {
            Files.deleteIfExists(python)
            Files.deleteIfExists(directory)
        }
    }

    @Test
    fun detectsRegularRuntimeFile() {
        val directory = Files.createTempDirectory("ldm-rootfs-file-test")
        val marker = directory.resolve(".scraper-ready")
        try {
            Files.write(marker, byteArrayOf(1))
            assertTrue(pathEntryExistsWithoutFollowingLinks(marker.toFile()))
            assertTrue(marker.toFile().isFile)
        } finally {
            Files.deleteIfExists(marker)
            Files.deleteIfExists(directory)
        }
    }

    @Test
    fun dependencyMarkerMustMatchTheActualBackendSpecification() {
        val directory = Files.createTempDirectory("ldm-runtime-fingerprint-test")
        val backend = directory.resolve("pyproject.toml")
        val marker = directory.resolve(".engine-deps-sha256")
        try {
            val content = "project dependencies = stable".toByteArray()
            Files.write(backend, content)
            Files.writeString(marker, sha256Hex(content.inputStream()) + "\n")
            assertTrue(fileMatchesSha256Marker(backend.toFile(), marker.toFile()))

            Files.writeString(marker, "0".repeat(64))
            assertFalse(fileMatchesSha256Marker(backend.toFile(), marker.toFile()))
        } finally {
            Files.deleteIfExists(marker)
            Files.deleteIfExists(backend)
            Files.deleteIfExists(directory)
        }
    }

    @Test
    fun missingOrSymlinkedFingerprintMarkerIsNotReady() {
        val directory = Files.createTempDirectory("ldm-runtime-marker-test")
        val backend = directory.resolve("pyproject.toml")
        val marker = directory.resolve(".engine-deps-sha256")
        val target = directory.resolve("external-marker")
        try {
            Files.writeString(backend, "content")
            assertFalse(fileMatchesSha256Marker(backend.toFile(), marker.toFile()))
            Files.writeString(target, sha256Hex("content".byteInputStream()))
            Files.createSymbolicLink(marker, target)
            assertFalse(fileMatchesSha256Marker(backend.toFile(), marker.toFile()))
        } finally {
            Files.deleteIfExists(marker)
            Files.deleteIfExists(target)
            Files.deleteIfExists(backend)
            Files.deleteIfExists(directory)
        }
    }
}
