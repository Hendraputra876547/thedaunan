import 'dart:io';
import 'package:flutter/material.dart';
import '../services/api_service.dart';

class ResultScreen extends StatefulWidget {
  final Map<String, dynamic>? result;
  final File? localImage;
  final VoidCallback? onScanAgain;

  const ResultScreen({
    super.key,
    this.result,
    this.localImage,
    this.onScanAgain,
  });

  @override
  State<ResultScreen> createState() => _ResultScreenState();
}

class _ResultScreenState extends State<ResultScreen> {
  Map<String, dynamic>? _activeData;
  List<dynamic> _historyList = [];
  bool _isLoading = false;
  bool _showAllHistory = false; // State untuk toggle Top 3 vs Semua Riwayat

  // Pemetaan nama tanaman ke nama ilmiah untuk tampilan kartu atas
  static const Map<String, String> _scientificSpecies = {
    'Tomato': 'Solanum lycopersicum L.',
    'Potato': 'Solanum tuberosum L.',
    'Corn (maize)': 'Zea mays L.',
    'Corn': 'Zea mays L.',
    'Apple': 'Malus domestica',
    'Grape': 'Vitis vinifera L.',
    'Pepper, bell': 'Capsicum annuum L.',
    'Bell pepper': 'Capsicum annuum L.',
    'Strawberry': 'Fragaria × ananassa',
    'Cherry': 'Prunus avium',
    'Cherry (including sour)': 'Prunus avium',
    'Peach': 'Prunus persica',
    'Soybean': 'Glycine max',
    'Squash': 'Cucurbita pepo',
    'Blueberry': 'Vaccinium corymbosum',
    'Raspberry': 'Rubus idaeus',
    'Orange': 'Citrus × sinensis',
  };

  // Pemetaan nama tanaman (Inggris -> Bahasa Indonesia)
  static const Map<String, String> _indonesianSpecies = {
    'Tomato': 'Tomat',
    'Potato': 'Kentang',
    'Corn (maize)': 'Jagung',
    'Corn': 'Jagung',
    'Apple': 'Apel',
    'Grape': 'Anggur',
    'Pepper, bell': 'Paprika',
    'Bell pepper': 'Paprika',
    'Strawberry': 'Stroberi',
    'Cherry': 'Ceri',
    'Cherry (including sour)': 'Ceri',
    'Peach': 'Persik',
    'Soybean': 'Kedelai',
    'Squash': 'Labu',
    'Blueberry': 'Bluberi',
    'Raspberry': 'Rasberi',
    'Orange': 'Jeruk',
  };

  static const Map<String, String> _indonesianDisease = {
    'healthy': 'Daun Sehat',
    'early blight': 'Bercak Kering (Early Blight)',
    'late blight': 'Hawar Daun / Busuk Daun (Late Blight)',
    'northern leaf blight': 'Hawar Daun Utara',
    'common rust': 'Karat Daun Jagung',
    'cedar apple rust': 'Karat Daun Apel',
    'apple scab': 'Kudis Daun Apel',
    'black rot': 'Busuk Hitam',
    'bacterial spot': 'Bercak Bakteri',
    'septoria leaf spot': 'Bercak Daun Septoria',
    'leaf mold': 'Jamur Daun (Leaf Mold)',
    'target spot': 'Bercak Target',
    'powdery mildew': 'Embun Tepung',
    'leaf scorch': 'Hangus Daun',
    'yellow leaf curl virus': 'Virus Keriting Kuning (TYLCV)',
    'mosaic virus': 'Virus Mosaik',
    'spider mites': 'Tungau Laba-Laba',
  };

  String _translateDisease(String rawDisease) {
    final key = rawDisease.trim().toLowerCase();
    for (final entry in _indonesianDisease.entries) {
      if (key.contains(entry.key)) return entry.value;
    }
    return rawDisease;
  }

  // Rekomendasi Penanganan Terpadu (IDM) berdasarkan kelompok patogen
  Map<String, dynamic> _getManagementAdvice(String rawDisease) {
    final lower = rawDisease.toLowerCase();

    if (lower.contains('healthy') || lower.contains('sehat')) {
      return {
        'patogen': 'Kondisi Normal (Tidak Terinfeksi)',
        'color': const Color(0xFF15803D),
        'bg': const Color(0xFFF0FDF4),
        'steps': [
          'Lanjutkan perawatan rutin: penyiraman secukupnya dan pemupukan berimbang.',
          'Jaga kebersihan lahan serta jarak tanam agar sirkulasi udara tetap baik.',
          'Lakukan pemantauan berkala untuk deteksi dini gejala penyakit.',
        ],
      };
    }

    if (lower.contains('virus') || lower.contains('mosaic') || lower.contains('curl')) {
      return {
        'patogen': 'Virus (Tidak Mempan Pestisida Kimia)',
        'color': const Color(0xFFB45309),
        'bg': const Color(0xFFFFFBEB),
        'steps': [
          'Segera cabut dan musnahkan tanaman yang terinfeksi berat agar tidak menular.',
          'Kendalikan serangga vektor penular (seperti kutu kebul atau kutu daun) dan pasang mulsa/perangkap.',
          'Gunakan benih tahan virus dan lakukan rotasi tanaman beda famili pada musim tanam berikutnya.',
        ],
      };
    }

    if (lower.contains('bacterial') || lower.contains('bakteri')) {
      return {
        'patogen': 'Bakteri',
        'color': const Color(0xFFDC2626),
        'bg': const Color(0xFFFEF2F2),
        'steps': [
          'Pangkas dan buang bagian daun yang bergejala; sterilkan alat pangkas sebelum dipakai ulang.',
          'Hindari penyiraman dari atas tajuk agar percikan air tidak menyebarkan bakteri.',
          'Pertimbangkan bakterisida sesuai dosis anjuran (misal berbahan aktif tembaga) atau agens hayati, serta rotasi tanaman.',
        ],
      };
    }

    if (lower.contains('mite') || lower.contains('tungau')) {
      return {
        'patogen': 'Hama / Tungau',
        'color': const Color(0xFF9333EA),
        'bg': const Color(0xFFFAF5FF),
        'steps': [
          'Semprot bagian bawah daun dengan aliran air atau larutan sabun nabati/pestisida botani.',
          'Jaga kelembapan lahan yang seimbang dan bersihkan gulma di sekitar tanaman.',
          'Gunakan akarisida secara bijak hanya jika populasi sudah melebihi ambang batas.',
        ],
      };
    }

    // Default: Jamur (blight, rust, spot, scab, rot, mildew, mold, scorch)
    return {
      'patogen': 'Jamur (Fungi)',
      'color': const Color(0xFF0369A1),
      'bg': const Color(0xFFF0F9FF),
      'steps': [
        'Pangkas daun yang terinfeksi parah dan jaga sanitasi lingkungan agar spora tidak menyebar.',
        'Atur jarak tanam dan sirkulasi udara untuk menekan kelembapan berlebih.',
        'Gunakan fungisida sesuai anjuran atau integrasikan dengan agens hayati seperti Trichoderma; lakukan rotasi tanaman beda famili.',
      ],
    };
  }

  String _translateSpecies(String rawSpecies) {
    final trimmed = rawSpecies.trim();
    return _indonesianSpecies[trimmed] ?? trimmed;
  }

  @override
  void initState() {
    super.initState();
    _activeData = widget.result;
    _fetchLatestHistory();
  }

  Future<void> _fetchLatestHistory() async {
    setState(() => _isLoading = true);
    try {
      final list = await ApiService.getHistory();
      if (mounted) {
        setState(() {
          _historyList = list;
          if (_activeData == null && list.isNotEmpty) {
            _activeData = Map<String, dynamic>.from(list.first);
          }
        });
      }
    } catch (_) {}
    if (mounted) setState(() => _isLoading = false);
  }

  @override
  Widget build(BuildContext context) {
    final bool isPushedPage = Navigator.canPop(context);

    final Widget content = _isLoading && _activeData == null
        ? const Center(child: CircularProgressIndicator(color: Color(0xFF198754)))
        : _activeData == null
            ? _buildEmptyState()
            : _buildResultBody(_activeData!, isPushedPage);

    if (isPushedPage) {
      return Scaffold(
        backgroundColor: const Color(0xFFF6F8F7),
        appBar: AppBar(
          backgroundColor: Colors.white,
          elevation: 0,
          centerTitle: true,
          title: const Column(
            children: [
              Text(
                'THEDAUNAN',
                style: TextStyle(
                  fontSize: 11,
                  fontWeight: FontWeight.w700,
                  letterSpacing: 1.5,
                  color: Color(0xFF198754),
                ),
              ),
              SizedBox(height: 2),
              Text(
                'Hasil Deteksi',
                style: TextStyle(
                  fontSize: 19,
                  fontWeight: FontWeight.bold,
                  color: Color(0xFF1E293B),
                ),
              ),
            ],
          ),
        ),
        body: content,
      );
    }

    return content;
  }

  Widget _buildEmptyState() {
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(24),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Icon(Icons.eco_outlined, size: 64, color: Colors.green.shade300),
            const SizedBox(height: 12),
            const Text(
              'Belum Ada Hasil Deteksi',
              style: TextStyle(fontSize: 17, fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 6),
            Text(
              'Silakan pindai citra daun terlebih dahulu melalui tab Pemindai.',
              textAlign: TextAlign.center,
              style: TextStyle(color: Colors.grey.shade600),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildResultBody(Map<String, dynamic> data, bool isPushedPage) {
    final String rawSpecies = (data['species'] ?? 'Unknown').toString();
    final String speciesId = _translateSpecies(rawSpecies);
    final String scientificName =
        _scientificSpecies[rawSpecies.trim()] ?? 'Spesies Teridentifikasi';
    final String disease = (data['disease'] ?? 'Tidak Dikenali').toString();
    final String diseaseId = _translateDisease(disease);
    final advice = _getManagementAdvice(disease);
    final List<String> adviceSteps = advice['steps'] as List<String>;
    final double confidence =
        double.tryParse('${data['disease_confidence'] ?? 0}') ?? 0.0;
    final bool isAccepted = confidence >= 65.0;
    final String? heatmapUrl = data['heatmap_url'];

    // Ambil Top 3 jika belum di-expand, atau seluruh list jika sudah di-expand
    final List<dynamic> displayedHistory =
        _showAllHistory ? _historyList : _historyList.take(3).toList();

    return RefreshIndicator(
      onRefresh: _fetchLatestHistory,
      child: SingleChildScrollView(
        physics: const AlwaysScrollableScrollPhysics(),
        padding: const EdgeInsets.fromLTRB(16, 12, 16, 24),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // 1. KARTU IDENTITAS TANAMAN (TAHAP 1)
            Container(
              padding: const EdgeInsets.symmetric(vertical: 16, horizontal: 18),
              decoration: BoxDecoration(
                color: Colors.white,
                borderRadius: BorderRadius.circular(18),
                boxShadow: [
                  BoxShadow(
                    color: Colors.black.withOpacity(0.04),
                    blurRadius: 10,
                    offset: const Offset(0, 2),
                  ),
                ],
              ),
              child: Column(
                children: [
                  const Row(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      Icon(Icons.eco, size: 15, color: Color(0xFF198754)),
                      SizedBox(width: 6),
                      Text(
                        'HASIL DETEKSI TANAMAN',
                        style: TextStyle(
                          fontSize: 11,
                          fontWeight: FontWeight.w800,
                          letterSpacing: 1.0,
                          color: Color(0xFF198754),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 6),
                  Text(
                    'Tanaman: $speciesId',
                    textAlign: TextAlign.center,
                    style: const TextStyle(
                      fontSize: 20,
                      fontWeight: FontWeight.bold,
                      color: Color(0xFF1E293B),
                    ),
                  ),
                  const SizedBox(height: 2),
                  Text(
                    scientificName,
                    style: TextStyle(
                      fontSize: 13,
                      fontStyle: FontStyle.italic,
                      color: Colors.grey.shade600,
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 14),

            // 2. KARTU UTAMA VISUALISASI GRAD-CAM & DIAGNOSIS PATOGEN
            Container(
              decoration: BoxDecoration(
                color: Colors.white,
                borderRadius: BorderRadius.circular(20),
                boxShadow: [
                  BoxShadow(
                    color: Colors.black.withOpacity(0.05),
                    blurRadius: 12,
                    offset: const Offset(0, 3),
                  ),
                ],
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  // Gambar Overlay Grad-CAM
                  ClipRRect(
                    borderRadius:
                        const BorderRadius.vertical(top: Radius.circular(20)),
                    child: heatmapUrl != null
                        ? Image.network(
                            heatmapUrl,
                            headers: ApiService.headers,
                            height: 240,
                            width: double.infinity,
                            fit: BoxFit.cover,
                            errorBuilder: (_, __, ___) => _fallbackImage(),
                          )
                        : _fallbackImage(),
                  ),

                  Padding(
                    padding: const EdgeInsets.all(16),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        // Legenda Gradasi Warna Grad-CAM
                        Row(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,
                          children: [
                            Text(
                              'Aktivitas Model Rendah',
                              style: TextStyle(
                                  fontSize: 11,
                                  fontWeight: FontWeight.w600,
                                  color: Colors.grey.shade700),
                            ),
                            const Text(
                              'Fokus Lesi Utama (Tinggi)',
                              style: TextStyle(
                                  fontSize: 11,
                                  fontWeight: FontWeight.bold,
                                  color: Color(0xFFDC2626)),
                            ),
                          ],
                        ),
                        const SizedBox(height: 6),
                        Container(
                          height: 6,
                          decoration: BoxDecoration(
                            borderRadius: BorderRadius.circular(4),
                            gradient: const LinearGradient(
                              colors: [
                                Color(0xFF2563EB),
                                Color(0xFF10B981),
                                Color(0xFFFACC15),
                                Color(0xFFDC2626),
                              ],
                            ),
                          ),
                        ),
                        const SizedBox(height: 12),

                        // Interpretasi Grad-CAM
                        RichText(
                          text: TextSpan(
                            style: TextStyle(
                                fontSize: 12.5,
                                height: 1.45,
                                color: Colors.grey.shade800),
                            children: const [
                              TextSpan(
                                text: 'Interpretasi Grad-CAM: ',
                                style: TextStyle(
                                    fontWeight: FontWeight.bold,
                                    color: Color(0xFF1E293B)),
                              ),
                              TextSpan(
                                text:
                                    'Area gradasi merah menandai bobot aktivasi neuron tertinggi pada jaringan daun yang terindikasi gejala patogen.',
                              ),
                            ],
                          ),
                        ),

                        const Divider(height: 28),

                        // Hasil Patogen & Badge Persentase Keyakinan
                        Row(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Expanded(
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  const Row(
                                    children: [
                                      Icon(Icons.coronavirus_outlined,
                                          size: 14, color: Color(0xFFDC2626)),
                                      SizedBox(width: 5),
                                      Text(
                                        'PATOGEN TERDETEKSI',
                                        style: TextStyle(
                                          fontSize: 11,
                                          fontWeight: FontWeight.w800,
                                          letterSpacing: 0.8,
                                          color: Color(0xFFDC2626),
                                        ),
                                      ),
                                    ],
                                  ),
                                  const SizedBox(height: 6),
                                  Text(
                                    diseaseId,
                                    style: const TextStyle(
                                      fontSize: 21,
                                      fontWeight: FontWeight.bold,
                                      height: 1.2,
                                      color: Color(0xFF1E293B),
                                    ),
                                  ),
                                  if (diseaseId != disease) ...[
                                    const SizedBox(height: 2),
                                    Text(
                                      disease,
                                      style: TextStyle(
                                        fontSize: 12,
                                        fontStyle: FontStyle.italic,
                                        color: Colors.grey.shade600,
                                      ),
                                    ),
                                  ],
                                ],
                              ),
                            ),
                            const SizedBox(width: 10),
                            Column(
                              crossAxisAlignment: CrossAxisAlignment.end,
                              children: [
                                Container(
                                  padding: const EdgeInsets.symmetric(
                                      horizontal: 14, vertical: 6),
                                  decoration: BoxDecoration(
                                    color: isAccepted
                                        ? const Color(0xFF15803D)
                                        : Colors.orange.shade700,
                                    borderRadius: BorderRadius.circular(20),
                                  ),
                                  child: Text(
                                    '${confidence.toStringAsFixed(1)}%',
                                    style: const TextStyle(
                                      color: Colors.white,
                                      fontWeight: FontWeight.bold,
                                      fontSize: 16,
                                    ),
                                  ),
                                ),
                                const SizedBox(height: 4),
                                Text(
                                  confidence >= 85
                                      ? 'Akurasi Sangat Tinggi'
                                      : (isAccepted
                                          ? 'Akurasi Memadai'
                                          : 'Perlu Kurasi Admin'),
                                  style: TextStyle(
                                    fontSize: 11,
                                    fontWeight: FontWeight.w600,
                                    color: isAccepted
                                        ? const Color(0xFF15803D)
                                        : Colors.orange.shade800,
                                  ),
                                ),
                              ],
                            ),
                          ],
                        ),

                        const SizedBox(height: 16),

                        // Kotak Threshold Validasi Model
                        Container(
                          padding: const EdgeInsets.all(12),
                          decoration: BoxDecoration(
                            color: const Color(0xFFF8FAFC),
                            borderRadius: BorderRadius.circular(12),
                            border: Border.all(color: const Color(0xFFE2E8F0)),
                          ),
                          child: Column(
                            children: [
                              Row(
                                mainAxisAlignment:
                                    MainAxisAlignment.spaceBetween,
                                children: [
                                  const Row(
                                    children: [
                                      Icon(Icons.tune,
                                          size: 15, color: Color(0xFF475569)),
                                      SizedBox(width: 6),
                                      Text(
                                        'Threshold Validasi Model',
                                        style: TextStyle(
                                            fontSize: 12,
                                            fontWeight: FontWeight.w600),
                                      ),
                                    ],
                                  ),
                                  Text(
                                    isAccepted
                                        ? 'Skor ≥ 65% (Diterima)'
                                        : 'Skor < 65% (Ragu)',
                                    style: TextStyle(
                                      fontSize: 12,
                                      fontWeight: FontWeight.bold,
                                      color: isAccepted
                                          ? const Color(0xFF15803D)
                                          : Colors.orange.shade800,
                                    ),
                                  ),
                                ],
                              ),
                              const SizedBox(height: 8),
                              ClipRRect(
                                borderRadius: BorderRadius.circular(6),
                                child: LinearProgressIndicator(
                                  value: (confidence / 100).clamp(0.0, 1.0),
                                  minHeight: 7,
                                  backgroundColor: const Color(0xFFE2E8F0),
                                  valueColor: AlwaysStoppedAnimation<Color>(
                                    isAccepted
                                        ? const Color(0xFF15803D)
                                        : Colors.orange.shade700,
                                  ),
                                ),
                              ),
                              const SizedBox(height: 6),
                              Row(
                                mainAxisAlignment:
                                    MainAxisAlignment.spaceBetween,
                                children: [
                                  Text('0%',
                                      style: TextStyle(
                                          fontSize: 10.5,
                                          color: Colors.grey.shade600)),
                                  Text(
                                    'Batas Kritis: 65%',
                                    style: TextStyle(
                                      fontSize: 10.5,
                                      fontWeight: FontWeight.w600,
                                      color: Colors.amber.shade800,
                                    ),
                                  ),
                                  Text('100%',
                                      style: TextStyle(
                                          fontSize: 10.5,
                                          color: Colors.grey.shade600)),
                                ],
                              ),
                            ],
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),

            const SizedBox(height: 16),

            // 2B. KARTU REKOMENDASI PENANGANAN TERPADU (IDM)
            Container(
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: Colors.white,
                borderRadius: BorderRadius.circular(18),
                boxShadow: [
                  BoxShadow(
                    color: Colors.black.withOpacity(0.04),
                    blurRadius: 10,
                    offset: const Offset(0, 2),
                  ),
                ],
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      const Row(
                        children: [
                          Icon(Icons.healing_outlined, size: 17, color: Color(0xFF146C43)),
                          SizedBox(width: 6),
                          Text(
                            'Rekomendasi Penanganan',
                            style: TextStyle(
                              fontSize: 14.5,
                              fontWeight: FontWeight.bold,
                              color: Color(0xFF1E293B),
                            ),
                          ),
                        ],
                      ),
                    ],
                  ),
                  const SizedBox(height: 8),
                  Container(
                    padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                    decoration: BoxDecoration(
                      color: advice['bg'] as Color,
                      borderRadius: BorderRadius.circular(8),
                    ),
                    child: Text(
                      'Kelompok Patogen: ${advice['patogen']}',
                      style: TextStyle(
                        fontSize: 11.5,
                        fontWeight: FontWeight.bold,
                        color: advice['color'] as Color,
                      ),
                    ),
                  ),
                  const SizedBox(height: 10),
                  ...adviceSteps.map(
                    (step) => Padding(
                      padding: const EdgeInsets.only(bottom: 6),
                      child: Row(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          const Padding(
                            padding: EdgeInsets.only(top: 5),
                            child: Icon(Icons.circle, size: 6, color: Color(0xFF146C43)),
                          ),
                          const SizedBox(width: 8),
                          Expanded(
                            child: Text(
                              step,
                              style: TextStyle(
                                fontSize: 12.5,
                                height: 1.4,
                                color: Colors.grey.shade800,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                  const SizedBox(height: 6),
                  Text(
                    'Catatan: Gunakan pestisida kimia secara bijak sesuai dosis anjuran agar tidak memicu resistensi patogen.',
                    style: TextStyle(
                      fontSize: 11,
                      fontStyle: FontStyle.italic,
                      color: Colors.grey.shade600,
                    ),
                  ),
                ],
              ),
            ),

            const SizedBox(height: 16),

            // 3. DUA TOMBOL AKSI BAWAH (SESUAI MOCKUP)
            FilledButton.icon(
              onPressed: () {
                ScaffoldMessenger.of(context).showSnackBar(
                  const SnackBar(
                    content: Text(
                        'Hasil diagnosis & Grad-CAM tersimpan di Riwayat Kebun.'),
                    backgroundColor: Color(0xFF15803D),
                  ),
                );
              },
              style: FilledButton.styleFrom(
                backgroundColor: const Color(0xFF146C43),
                padding: const EdgeInsets.symmetric(vertical: 15),
                shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(12)),
              ),
              icon: const Icon(Icons.save_outlined),
              label: const Text('Simpan Hasil ke Riwayat Kebun',
                  style: TextStyle(fontWeight: FontWeight.bold)),
            ),
            const SizedBox(height: 10),
            OutlinedButton.icon(
              onPressed: () {
                if (isPushedPage) {
                  Navigator.pop(context);
                } else if (widget.onScanAgain != null) {
                  widget.onScanAgain!();
                }
              },
              style: OutlinedButton.styleFrom(
                backgroundColor: Colors.white,
                foregroundColor: const Color(0xFF146C43),
                side: const BorderSide(color: Color(0xFFCBD5E1)),
                padding: const EdgeInsets.symmetric(vertical: 15),
                shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(12)),
              ),
              icon: const Icon(Icons.camera_alt_outlined),
              label: const Text('Pindai Daun Lain',
                  style: TextStyle(fontWeight: FontWeight.w600)),
            ),

            // 4. RIWAYAT PEMINDAIAN SEBELUMNYA (TOP 3 + DROPDOWN)
            if (_historyList.length > 1) ...[
              const SizedBox(height: 24),
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  const Text(
                    'Riwayat Pemindaian Kebun Lainnya',
                    style: TextStyle(
                        fontSize: 15,
                        fontWeight: FontWeight.bold,
                        color: Color(0xFF1E293B)),
                  ),
                  Text(
                    '${displayedHistory.length} dari ${_historyList.length}',
                    style: TextStyle(fontSize: 12, color: Colors.grey.shade600),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              ...displayedHistory.map((item) {
                final String itemSpeciesId =
                    _translateSpecies((item['species'] ?? '').toString());
                return Card(
                  margin: const EdgeInsets.only(bottom: 8),
                  color: Colors.white,
                  elevation: 0.5,
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: ListTile(
                    onTap: () => setState(
                        () => _activeData = Map<String, dynamic>.from(item)),
                    leading: ClipRRect(
                      borderRadius: BorderRadius.circular(8),
                      child: Image.network(
                        item['heatmap_url'],
                        headers: ApiService.headers,
                        width: 48,
                        height: 48,
                        fit: BoxFit.cover,
                        errorBuilder: (_, __, ___) => const Icon(Icons.image),
                      ),
                    ),
                    title: Text('$itemSpeciesId • ${item['disease']}',
                        style: const TextStyle(
                            fontWeight: FontWeight.bold, fontSize: 13)),
                    subtitle: Text(
                        'Keyakinan: ${item['disease_confidence']}% • ${item['timestamp']}',
                        style: const TextStyle(fontSize: 11.5)),
                    trailing: const Icon(Icons.chevron_right),
                  ),
                );
              }),

              // Tombol Dropdown / Expand jika riwayat > 3
              if (_historyList.length > 3)
                Center(
                  child: TextButton.icon(
                    onPressed: () {
                      setState(() {
                        _showAllHistory = !_showAllHistory;
                      });
                    },
                    style: TextButton.styleFrom(
                      foregroundColor: const Color(0xFF146C43),
                      padding: const EdgeInsets.symmetric(
                          horizontal: 16, vertical: 8),
                    ),
                    icon: Icon(
                      _showAllHistory
                          ? Icons.keyboard_arrow_up_rounded
                          : Icons.keyboard_arrow_down_rounded,
                    ),
                    label: Text(
                      _showAllHistory
                          ? 'Tampilkan Lebih Sedikit'
                          : 'Lihat Semua Riwayat (${_historyList.length - 3} lainnya)',
                      style: const TextStyle(fontWeight: FontWeight.w600),
                    ),
                  ),
                ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _fallbackImage() {
    if (widget.localImage != null) {
      return Image.file(widget.localImage!,
          height: 240, width: double.infinity, fit: BoxFit.cover);
    }
    return Container(
      height: 200,
      color: Colors.grey.shade200,
      child: const Center(child: Icon(Icons.image_not_supported, size: 48)),
    );
  }
}