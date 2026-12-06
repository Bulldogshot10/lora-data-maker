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
}
