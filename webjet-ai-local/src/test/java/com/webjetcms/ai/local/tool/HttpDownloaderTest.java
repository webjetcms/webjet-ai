package com.webjetcms.ai.local.tool;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.URI;
import java.net.http.HttpClient;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import com.sun.net.httpserver.HttpServer;

class HttpDownloaderTest {
    @TempDir
    Path temporaryDirectory;

    @ParameterizedTest
    @ValueSource(booleans = {true, false})
    void timesOutStalledBodiesThenRetriesOrCleansUp(boolean retrySucceeds) throws Exception {
        byte[] model = "complete model fixture".getBytes(StandardCharsets.UTF_8);
        AtomicInteger requests = new AtomicInteger();
        CountDownLatch releaseStalledBodies = new CountDownLatch(1);
        var serverExecutor = Executors.newCachedThreadPool();
        var downloadExecutor = Executors.newSingleThreadExecutor();
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.setExecutor(serverExecutor);
        server.createContext("/model", exchange -> {
            int attempt = requests.incrementAndGet();
            try {
                exchange.sendResponseHeaders(200, model.length);
                if (retrySucceeds && attempt > 1) {
                    exchange.getResponseBody().write(model);
                } else {
                    exchange.getResponseBody().write(model, 0, 1);
                    exchange.getResponseBody().flush();
                    releaseStalledBodies.await(10, TimeUnit.SECONDS);
                }
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
            } finally {
                exchange.close();
            }
        });
        server.start();
        try {
            Path destination = temporaryDirectory.resolve("model");
            DownloadRequest request = new DownloadRequest(
                URI.create("http://127.0.0.1:" + server.getAddress().getPort() + "/model"),
                destination, model.length, Hashes.sha256(model));
            List<Long> delays = new ArrayList<>();
            List<String> progress = new ArrayList<>();
            HttpDownloader downloader = new HttpDownloader(HttpClient.newHttpClient(), 2, delays::add,
                Duration.ofMillis(500));
            var result = downloadExecutor.submit(() -> downloader.download(request, progress::add));
            if (retrySucceeds) {
                assertEquals(model.length, result.get(5, TimeUnit.SECONDS).size());
                assertArrayEquals(model, Files.readAllBytes(destination));
            } else {
                ExecutionException failure = assertThrows(ExecutionException.class,
                    () -> result.get(5, TimeUnit.SECONDS));
                IOException timeout = assertInstanceOf(IOException.class, failure.getCause());
                assertTrue(timeout.getMessage().contains("body timed out"));
                assertFalse(Files.exists(destination));
            }
            assertEquals(2, requests.get());
            assertEquals(List.of(1_000L), delays);
            assertEquals(1, progress.size());
            assertTrue(progress.get(0).contains("body timed out"));
        } finally {
            releaseStalledBodies.countDown();
            server.stop(0);
            serverExecutor.shutdownNow();
            downloadExecutor.shutdownNow();
        }
    }
}
