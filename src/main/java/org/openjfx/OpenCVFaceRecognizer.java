package org.openjfx;

import java.io.File;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.bytedeco.opencv.global.opencv_core.CV_32F;
import static org.bytedeco.opencv.global.opencv_core.add;
import static org.bytedeco.opencv.global.opencv_core.flip;
import static org.bytedeco.opencv.global.opencv_core.normalize;
import static org.bytedeco.opencv.global.opencv_core.transpose;
import static org.bytedeco.opencv.global.opencv_imgcodecs.imread;
import static org.bytedeco.opencv.global.opencv_imgproc.resize;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Size;
import org.bytedeco.opencv.opencv_objdetect.FaceDetectorYN;
import org.bytedeco.opencv.opencv_objdetect.FaceRecognizerSF;

public class OpenCVFaceRecognizer {
    private final FaceRecognizerSF recognizer;
    private final FaceDetectorYN detector;

    private final Map<Integer, List<Mat>> embeddings = new HashMap<>();
    private final Map<Integer, String> labelMap = new HashMap<>();
    private final Map<Integer, Mat> centroids = new HashMap<>();

    private final Size targetSize = new Size(112, 112);

    private double cosineThreshold = 0.39;
    private double l2Threshold     = 1.04;
    private double alphaCosine     = 0.8;


    // Training-time rescue settings
    private final float relaxedTrainScoreThr = 0.65f;
    private final int minShortSideForUp = 800;

    public OpenCVFaceRecognizer(String trainingDir, String sfacePath, String yunetPath) {
        recognizer = FaceRecognizerSF.create(sfacePath, "");
        detector   = FaceDetectorYN.create(
            yunetPath, "", new Size(320, 320),
            0.9f, 0.3f, 5000,
            0, 0
        );

        File root = new File(trainingDir);
        File[] imageFiles = root.listFiles((dir, name) ->
            name.toLowerCase().endsWith(".jpg") || name.toLowerCase().endsWith(".png")
        );

        if (imageFiles == null || imageFiles.length == 0) {
            throw new RuntimeException("⚠️ No training images in " + trainingDir);
        }

        for (File image : imageFiles) {
            Mat img = imread(image.getAbsolutePath());
            if (img.empty()) {
                System.err.println("⚠️ Failed to read " + image.getName());
                continue;
            }

            String[] parts = image.getName().split("-");
            int label = Integer.parseInt(parts[0]);
            String name = parts.length > 1 ? parts[1].replaceAll("\\.[^.]+$", "") : ("Person-" + label);
            labelMap.put(label, name);

            Mat faceRow = detectFirstFaceRobust(img);
            if (faceRow == null) {
                System.err.println("⚠️ No face in " + image.getName());
                continue;
            }

            Mat aligned = new Mat();
            recognizer.alignCrop(img, faceRow, aligned);

            Mat resized = new Mat();
            resize(aligned, resized, targetSize);

            Mat feature = new Mat();
            recognizer.feature(resized, feature);

            embeddings.computeIfAbsent(label, k -> new ArrayList<>()).add(feature.clone());
            System.out.println("✅ Added embedding for " + name);
        }

        recomputeCentroids();
    }

    /** Robust detection with relaxed threshold, upscale, rotations */
    private Mat detectFirstFaceRobust(Mat img) {
        Mat faces = new Mat();

        // (1) strict detection
        detector.setInputSize(new Size(img.cols(), img.rows()));
        detector.detect(img, faces);
        if (faces.rows() > 0) return faces.row(0).clone();

        // (2) relaxed threshold
        float oldThr = detector.getScoreThreshold();
        detector.setScoreThreshold(relaxedTrainScoreThr);
        detector.detect(img, faces);
        detector.setScoreThreshold(oldThr);
        if (faces.rows() > 0) return faces.row(0).clone();

        // (3) upscale if too small
        if (Math.min(img.cols(), img.rows()) < minShortSideForUp) {
            Mat up = new Mat();
            resize(img, up, new Size(img.cols()*2, img.rows()*2));
            detector.setInputSize(new Size(up.cols(), up.rows()));
            detector.setScoreThreshold(relaxedTrainScoreThr);
            detector.detect(up, faces);
            detector.setScoreThreshold(oldThr);
            if (faces.rows() > 0) return faces.row(0).clone();
        }

        // (4) rotations
        for (int k = 1; k <= 3; k++) {
            Mat rot = rotate90k(img, k);
            detector.setInputSize(new Size(rot.cols(), rot.rows()));
            detector.setScoreThreshold(relaxedTrainScoreThr);
            detector.detect(rot, faces);
            detector.setScoreThreshold(oldThr);
            if (faces.rows() > 0) return faces.row(0).clone();
        }

        return null;
    }

    /** Rotate image by 90*k degrees */
    private Mat rotate90k(Mat src, int k) {
        Mat dst = new Mat();
        k = ((k % 4) + 4) % 4;
        if (k == 0) return src.clone();
        if (k == 1) { transpose(src, dst); flip(dst, dst, 1); return dst; }
        if (k == 2) { flip(src, dst, -1); return dst; }
        transpose(src, dst); flip(dst, dst, 0); return dst;
    }

    /** Compute normalized centroid per identity */
    private void recomputeCentroids() {
        centroids.clear();
        for (var e : embeddings.entrySet()) {
            int label = e.getKey();
            List<Mat> feats = e.getValue();
            if (feats.isEmpty()) continue;

            Mat sum = Mat.zeros(feats.get(0).rows(), feats.get(0).cols(), CV_32F).asMat();
            for (Mat f : feats) add(sum, f, sum);

            sum.convertTo(sum, CV_32F, 1.0 / feats.size(), 0.0);
            normalize(sum, sum);

            centroids.put(label, sum);
        }
        System.out.println("✅ Centroids recomputed");
    }

    // ---------------- Prediction ----------------

    public static class Prediction {
        public final String name;
        public final double cosine, l2, fused;
        public final boolean accepted;
        public Prediction(String name, double cosine, double l2, double fused, boolean accepted) {
            this.name = name; this.cosine = cosine; this.l2 = l2; this.fused = fused; this.accepted = accepted;
        }
    }

    public String predictName(Mat frame, Mat detectionRow) {
        Prediction p = predictWithScores(frame, detectionRow);
        return p.accepted ? p.name : "Unknown";
    }

    public Prediction predictWithScores(Mat frame, Mat detectionRow) {
        Mat aligned = new Mat();
        recognizer.alignCrop(frame, detectionRow, aligned);

        Mat resized = new Mat();
        resize(aligned, resized, targetSize);

        Mat q = new Mat();
        recognizer.feature(resized, q);
        normalize(q, q);

        String bestName = "Unknown";
        double bestCos = -1, bestL2 = Double.MAX_VALUE, bestFused = -1;

        for (var e : centroids.entrySet()) {
            int label = e.getKey();
            Mat c = e.getValue();

            double cos = recognizer.match(q, c, FaceRecognizerSF.FR_COSINE);
            double l2  = recognizer.match(q, c, FaceRecognizerSF.FR_NORM_L2);

            double cosConf = Math.min(1.0, cos / cosineThreshold);
            double l2Conf  = Math.min(1.0, l2Threshold / Math.max(l2, 1e-9));
            double fused   = alphaCosine * cosConf + (1 - alphaCosine) * l2Conf;

            if (fused > bestFused) {
                bestFused = fused;
                bestCos = cos;
                bestL2  = l2;
                bestName = labelMap.getOrDefault(label, "Person-" + label);
            }
        }

        boolean accept = bestCos >= cosineThreshold && bestL2 <= l2Threshold;
        return new Prediction(accept ? bestName : "Unknown", bestCos, bestL2, bestFused, accept);
    }
}
