// ImageJ itself as the oracle for CellQuant's ROI files (tests/editor/imagej_oracle).
//
// Run headless with Fiji's own JDK and ij.jar, in single-file source mode:
//   java -Djava.awt.headless=true -cp <Fiji>/jars/ij-<v>.jar ImageJOracle.java read  <out.jsonl> <file.roi|file.zip>...
//   java -Djava.awt.headless=true -cp <Fiji>/jars/ij-<v>.jar ImageJOracle.java write <dir> <out.jsonl>
//   java -Djava.awt.headless=true -cp <Fiji>/jars/ij-<v>.jar ImageJOracle.java fuzz  <dir> <out.jsonl> <seed> <n>
//
// read:  decodes every .roi file and every ".roi" entry of every zip exactly as ImageJ 1.54's
//        RoiManager.openZip does (ZipInputStream, entries whose name ends with ".roi", the bytes
//        read to the end, new RoiDecoder(bytes, name).getRoi()), and prints one JSON line per ROI.
// write: makes the ROI kinds CellQuant's importer reads (and some it skips) with ImageJ's own
//        classes, saves each with RoiEncoder as <dir>/<name>.roi and all of them as
//        <dir>/ImageJ RoiSet.zip (as RoiManager saves: one ZipEntry "<name>.roi" each), then
//        reads the files back as in read mode.
// fuzz:  <n> seeded random ROIs of every area kind (polygons with integer, quarter-pixel and
//        arbitrary float vertices, freehand, traced, ovals and rectangles at sub-pixel
//        positions, composites of random polygons), saved only as <dir>/fuzz RoiSet.zip and
//        read back as in read mode: many more exact ties with pixel centres than `write`.
//
// A JSON line: {"file", "entry", "type", "subtype"?, "name", "bounds": [x, y, w, h],
// "position": [p, c, z, t], "subpixel", "n", "xs", "ys" (getFloatPolygon), "mask": [[y, x0, x1], ...]}
// "mask" is getMask() (null for a rectangle: its whole bounds) in image coordinates, as runs
// [x0, x1) per row. Nothing opens a window.
import ij.gui.*;
import ij.io.RoiDecoder;
import ij.io.RoiEncoder;
import ij.process.FloatPolygon;
import ij.process.ImageProcessor;

import java.awt.Rectangle;
import java.awt.geom.Ellipse2D;
import java.awt.geom.GeneralPath;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.zip.*;

public class ImageJOracle {
    public static void main(String[] args) throws Exception {
        System.setProperty("java.awt.headless", "true");
        if (args.length >= 3 && args[0].equals("read")) {
            try (PrintWriter out = writer(args[1])) {
                for (int i = 2; i < args.length; i++) readFile(new File(args[i]), out);
            }
        } else if (args.length == 3 && args[0].equals("write")) {
            File dir = new File(args[1]);
            List<File> files = write(dir);
            try (PrintWriter out = writer(args[2])) {
                for (File f : files) readFile(f, out);
            }
        } else if (args.length == 3 && args[0].equals("attributes")) {
            File dir = new File(args[1]);
            dir.mkdirs();
            File zip = new File(dir, "attributes RoiSet.zip");
            writeZip(zip, attributes());
            try (PrintWriter out = writer(args[2])) {
                readFile(zip, out);
            }
        } else if (args.length == 5 && args[0].equals("fuzz")) {
            File dir = new File(args[1]);
            dir.mkdirs();
            File zip = new File(dir, "fuzz RoiSet.zip");
            writeZip(zip, fuzz(Long.parseLong(args[3]), Integer.parseInt(args[4])));
            try (PrintWriter out = writer(args[2])) {
                readFile(zip, out);
            }
        } else {
            System.err.println("usage: read <out.jsonl> <files...> | write <dir> <out.jsonl> | attributes <dir> <out.jsonl> | fuzz <dir> <out.jsonl> <seed> <n>");
            System.exit(2);
        }
    }

    static PrintWriter writer(String path) throws IOException {
        return new PrintWriter(new BufferedWriter(new OutputStreamWriter(new FileOutputStream(path), StandardCharsets.UTF_8)));
    }

    static void readFile(File f, PrintWriter out) throws IOException {
        if (f.getName().toLowerCase().endsWith(".zip")) {
            // RoiManager.openZip, step for step.
            try (ZipInputStream in = new ZipInputStream(new FileInputStream(f))) {
                byte[] buf = new byte[1024];
                ZipEntry entry;
                while ((entry = in.getNextEntry()) != null) {
                    String name = entry.getName();
                    if (!name.endsWith(".roi")) continue;
                    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
                    int len;
                    while ((len = in.read(buf)) > 0) bytes.write(buf, 0, len);
                    Roi roi = new RoiDecoder(bytes.toByteArray(), name).getRoi();
                    emit(out, f.getName(), name, roi);
                }
            }
        } else {
            byte[] bytes = Files.readAllBytes(f.toPath());
            emit(out, f.getName(), f.getName(), new RoiDecoder(bytes, f.getName()).getRoi());
        }
    }

    static void emit(PrintWriter out, String file, String entry, Roi roi) {
        StringBuilder s = new StringBuilder("{");
        s.append("\"file\":").append(str(file)).append(",\"entry\":").append(str(entry));
        if (roi == null) {
            out.println(s.append(",\"type\":null}"));
            return;
        }
        Rectangle b = roi.getBounds();
        s.append(",\"type\":").append(roi.getType());
        s.append(",\"name\":").append(str(roi.getName()));
        s.append(",\"bounds\":[").append(b.x).append(',').append(b.y).append(',').append(b.width).append(',').append(b.height).append(']');
        s.append(",\"position\":[").append(roi.getPosition()).append(',').append(roi.getCPosition()).append(',')
         .append(roi.getZPosition()).append(',').append(roi.getTPosition()).append(']');
        s.append(",\"subpixel\":").append(roi.subPixelResolution());
        FloatPolygon fp = roi.getFloatPolygon();
        s.append(",\"n\":").append(fp == null ? 0 : fp.npoints);
        if (fp != null) {
            s.append(",\"xs\":").append(floats(fp.xpoints, fp.npoints)).append(",\"ys\":").append(floats(fp.ypoints, fp.npoints));
        }
        boolean area = roi.isArea();
        s.append(",\"area\":").append(area);
        if (area) {
            ImageProcessor mask = roi.getMask();
            s.append(",\"mask\":[");
            boolean first = true;
            for (int y = 0; y < b.height; y++) {
                int x = 0;
                while (x < b.width) {
                    while (x < b.width && !in(mask, x, y)) x++;
                    int x0 = x;
                    while (x < b.width && in(mask, x, y)) x++;
                    if (x > x0) {
                        if (!first) s.append(',');
                        first = false;
                        s.append('[').append(b.y + y).append(',').append(b.x + x0).append(',').append(b.x + x).append(']');
                    }
                }
            }
            s.append(']');
        }
        out.println(s.append('}'));
    }

    static boolean in(ImageProcessor mask, int x, int y) {
        return mask == null || mask.get(x, y) != 0;
    }

    static String floats(float[] v, int n) {
        StringBuilder s = new StringBuilder("[");
        for (int i = 0; i < n; i++) {
            if (i > 0) s.append(',');
            s.append(Float.toString(v[i]));
        }
        return s.append(']').toString();
    }

    static String str(String v) {
        if (v == null) return "null";
        StringBuilder s = new StringBuilder("\"");
        for (char c : v.toCharArray()) {
            if (c == '"' || c == '\\') s.append('\\').append(c);
            else if (c < 0x20) s.append(String.format("\\u%04x", (int) c));
            else s.append(c);
        }
        return s.append('"').toString();
    }

    /**
     * ROIs whose outline or plane depends on attributes beyond their points: a
     * spline-fitted polygon, a rounded rectangle, a rotated rectangle, and ROIs
     * tied to a stack slice or a hyperstack channel / slice / frame (and to the
     * first plane). Saved only as <dir>/attributes RoiSet.zip.
     */
    static List<Roi> attributes() {
        List<Roi> r = new ArrayList<>();
        PolygonRoi spline = new PolygonRoi(new int[]{10, 40, 52, 20}, new int[]{10, 6, 40, 46}, 4, Roi.POLYGON);
        spline.fitSpline();
        r.add(named(spline, "spline fitted"));
        Roi rounded = new Roi(60, 10, 30, 20);
        rounded.setCornerDiameter(10);
        r.add(named(rounded, "rounded rectangle"));
        r.add(named(new RotatedRectRoi(100, 20, 140, 50, 15), "rotated rectangle"));
        Roi slice3 = new PolygonRoi(new int[]{10, 30, 20}, new int[]{60, 60, 80}, 3, Roi.POLYGON);
        slice3.setPosition(3);
        r.add(named(slice3, "on slice 3"));
        Roi slice1 = new Roi(40, 60, 10, 10);
        slice1.setPosition(1);
        r.add(named(slice1, "on slice 1"));
        Roi c2 = new Roi(60, 60, 10, 10);
        c2.setPosition(2, 1, 1);
        r.add(named(c2, "on channel 2"));
        Roi z2 = new Roi(80, 60, 10, 10);
        z2.setPosition(1, 2, 1);
        r.add(named(z2, "on z 2"));
        Roi t5 = new Roi(100, 60, 10, 10);
        t5.setPosition(1, 1, 5);
        r.add(named(t5, "on frame 5"));
        Roi first = new Roi(120, 60, 10, 10);
        first.setPosition(1, 1, 1);
        r.add(named(first, "on the first plane"));
        r.add(named(new Roi(140, 60, 10, 10), "on every plane"));
        return r;
    }

    /** The ROI kinds, made with ImageJ's classes. Every name is unique. */
    static List<Roi> rois() {
        List<Roi> r = new ArrayList<>();
        Roi rect = new Roi(3, 7, 6, 5);
        rect.setName("rect");
        rect.setPosition(2, 3, 4);
        r.add(rect);
        Roi subRect = new Roi(10.5, 100.25, 7.5, 6.0);
        subRect.setName("rect sub-pixel");
        r.add(subRect);
        OvalRoi oval = new OvalRoi(2, 20, 15, 9);
        oval.setName("oval");
        oval.setPosition(5);
        r.add(oval);
        r.add(named(new PolygonRoi(new int[]{3, 18, 25, 9}, new int[]{33, 32, 44, 50}, 4, Roi.POLYGON), "polygon"));
        r.add(named(new PolygonRoi(new int[]{40, 52, 55, 47, 41}, new int[]{3, 2, 12, 17, 11}, 5, Roi.FREEROI), "freehand"));
        // A staircase outline on pixel corners, as the wand traces.
        r.add(named(new PolygonRoi(new int[]{60, 64, 64, 66, 66, 61, 61, 60}, new int[]{20, 20, 23, 23, 27, 27, 24, 24}, 8, Roi.TRACED_ROI), "traced"));
        r.add(named(new PolygonRoi(new FloatPolygon(new float[]{70.3f, 84.8f, 80.1f, 71.6f}, new float[]{40.2f, 42.7f, 55.5f, 51.9f}), Roi.POLYGON), "polygon sub-pixel"));
        r.add(named(new PolygonRoi(new FloatPolygon(new float[]{90.5f, 99.5f, 99.5f, 90.5f}, new float[]{3.5f, 3.5f, 9.5f, 9.5f}), Roi.FREEROI), "freehand sub-pixel"));
        r.add(named(new PolygonRoi(new int[]{40000, 40012, 40006}, new int[]{3, 3, 15}, 3, Roi.POLYGON), "polygon beyond 32767"));
        // Composites: a square with a square hole, two disjoint parts, two overlapping squares
        // drawn the same way round (non-zero and even-odd fills differ there), a curved shape.
        ShapeRoi hole = new ShapeRoi(new Roi(30, 60, 20, 20)).xor(new ShapeRoi(new Roi(36, 66, 6, 6)));
        r.add(named(hole, "composite with a hole"));
        ShapeRoi parts = new ShapeRoi(new Roi(60, 62, 10, 10)).or(new ShapeRoi(new OvalRoi(75, 64, 12, 9)));
        r.add(named(parts, "composite in two parts"));
        GeneralPath overlap = new GeneralPath(GeneralPath.WIND_NON_ZERO);
        overlap.append(new Rectangle(5, 90, 20, 20), false);
        overlap.append(new Rectangle(15, 100, 20, 20), false);
        r.add(named(new ShapeRoi(overlap), "composite overlapping squares"));
        r.add(named(new ShapeRoi(new Ellipse2D.Double(40.3, 95.7, 15.2, 10.5)), "composite curved"));
        r.add(named(new EllipseRoi(95, 30, 115, 45, 0.5), "ellipse"));
        // Not areas: skipped by the importer.
        r.add(named(new PointRoi(new int[]{5, 9}, new int[]{5, 7}, 2), "points"));
        r.add(named(new Line(1, 1, 9, 9), "line"));
        r.add(named(new PolygonRoi(new int[]{20, 30, 30}, new int[]{120, 120, 110}, 3, Roi.ANGLE), "angle"));
        // Seeded random cases, so the fill rule is not fitted to a few hand-made shapes.
        Random rng = new Random(12);
        for (int i = 0; i < 25; i++) {
            int k = 3 + rng.nextInt(9);
            float[] xs = new float[k], ys = new float[k];
            for (int j = 0; j < k; j++) {
                double a = 2 * Math.PI * j / k + rng.nextDouble() * 0.5, rad = 3 + rng.nextDouble() * 14;
                // Quarter-pixel steps make exact ties with pixel centres common.
                xs[j] = (float) (Math.round((30 + rad * Math.cos(a)) * 4) / 4.0);
                ys[j] = (float) (Math.round((30 + rad * Math.sin(a)) * 4) / 4.0);
            }
            r.add(named(new PolygonRoi(new FloatPolygon(xs, ys), i % 2 == 0 ? Roi.POLYGON : Roi.FREEROI), "random sub-pixel " + i));
        }
        for (int i = 0; i < 15; i++) {
            int k = 3 + rng.nextInt(9);
            int[] xs = new int[k], ys = new int[k];
            for (int j = 0; j < k; j++) {
                xs[j] = 5 + rng.nextInt(40);
                ys[j] = 5 + rng.nextInt(40);
            }
            r.add(named(new PolygonRoi(xs, ys, k, i % 3 == 0 ? Roi.TRACED_ROI : Roi.POLYGON), "random integer " + i));
        }
        for (int i = 0; i < 12; i++) {
            r.add(named(new OvalRoi(3 + rng.nextInt(10), 3 + rng.nextInt(10), 1 + rng.nextInt(30), 1 + rng.nextInt(30)), "random oval " + i));
        }
        for (int i = 0; i < 8; i++) {
            double x = rng.nextInt(80) / 4.0, y = rng.nextInt(80) / 4.0, w = 1 + rng.nextInt(60) / 4.0, h = 1 + rng.nextInt(60) / 4.0;
            r.add(named(new Roi(x, y, w, h), "random rect sub-pixel " + i));
            r.add(named(new OvalRoi(x, y, w, h), "random oval sub-pixel " + i));
        }
        return r;
    }

    static Roi named(Roi roi, String name) {
        roi.setName(name);
        return roi;
    }

    static List<File> write(File dir) throws IOException {
        dir.mkdirs();
        List<Roi> rois = rois();
        List<File> files = new ArrayList<>();
        for (Roi roi : rois) {
            File f = new File(dir, roi.getName() + ".roi");
            try (OutputStream o = new BufferedOutputStream(new FileOutputStream(f))) {
                new RoiEncoder(o).write(roi);
            }
            files.add(f);
        }
        File zip = new File(dir, "ImageJ RoiSet.zip");
        writeZip(zip, rois);
        files.add(zip);
        return files;
    }

    /** As RoiManager saves a RoiSet: one ZipEntry "<name>.roi" per ROI. */
    static void writeZip(File zip, List<Roi> rois) throws IOException {
        try (ZipOutputStream zos = new ZipOutputStream(new BufferedOutputStream(new FileOutputStream(zip)))) {
            for (Roi roi : rois) {
                zos.putNextEntry(new ZipEntry(roi.getName() + ".roi"));
                zos.write(RoiEncoder.saveAsByteArray(roi));
                zos.closeEntry();
            }
        }
    }

    /** A coordinate: integer, quarter-pixel or arbitrary float, around `c` within `r`. */
    static float coord(Random rng, int grid, double c, double r) {
        double v = c + (rng.nextDouble() * 2 - 1) * r;
        if (grid == 0) return (float) Math.round(v);
        if (grid == 1) return (float) (Math.round(v * 4) / 4.0);
        return (float) v;
    }

    static FloatPolygon randomPolygon(Random rng, int grid, double cx, double cy) {
        int k = 3 + rng.nextInt(12);
        float[] xs = new float[k], ys = new float[k];
        for (int j = 0; j < k; j++) {
            xs[j] = coord(rng, grid, cx, 18);
            ys[j] = coord(rng, grid, cy, 18);
        }
        return new FloatPolygon(xs, ys);
    }

    static List<Roi> fuzz(long seed, int n) {
        Random rng = new Random(seed);
        List<Roi> r = new ArrayList<>();
        int[] polyTypes = {Roi.POLYGON, Roi.FREEROI, Roi.TRACED_ROI};
        for (int i = 0; r.size() < n; i++) {
            int kind = i % 6, grid = rng.nextInt(3);
            double cx = 20 + rng.nextInt(20), cy = 20 + rng.nextInt(20);
            Roi roi;
            if (kind <= 2) {
                FloatPolygon fp = randomPolygon(rng, grid, cx, cy);
                int type = polyTypes[kind];
                if (grid == 0) {
                    int[] xs = new int[fp.npoints], ys = new int[fp.npoints];
                    for (int j = 0; j < fp.npoints; j++) { xs[j] = (int) fp.xpoints[j]; ys[j] = (int) fp.ypoints[j]; }
                    roi = new PolygonRoi(xs, ys, fp.npoints, type);
                } else {
                    roi = new PolygonRoi(fp, type);
                }
            } else if (kind == 3) {
                double x = coord(rng, grid, cx, 10), y = coord(rng, grid, cy, 10);
                double w = Math.max(0.25, coord(rng, grid, 12, 11)), h = Math.max(0.25, coord(rng, grid, 12, 11));
                roi = new OvalRoi(x, y, w, h);
            } else if (kind == 4) {
                double x = coord(rng, grid, cx, 10), y = coord(rng, grid, cy, 10);
                double w = Math.max(0.25, coord(rng, grid, 12, 11)), h = Math.max(0.25, coord(rng, grid, 12, 11));
                roi = new Roi(x, y, w, h);
            } else {
                ShapeRoi a = new ShapeRoi(new PolygonRoi(randomPolygon(rng, grid, cx, cy), Roi.POLYGON));
                ShapeRoi b = new ShapeRoi(new PolygonRoi(randomPolygon(rng, grid, cx + 6, cy + 6), Roi.POLYGON));
                int op = rng.nextInt(3);
                roi = op == 0 ? a.xor(b) : op == 1 ? a.or(b) : a.not(b);
            }
            roi.setName("fuzz " + i);
            r.add(roi);
        }
        return r;
    }
}
