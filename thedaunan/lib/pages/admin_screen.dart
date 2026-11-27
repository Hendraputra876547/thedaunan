import 'dart:async';
import 'package:flutter/material.dart';
import '../services/api_service.dart';

class AdminScreen extends StatefulWidget {
  const AdminScreen({super.key});

  @override
  State<AdminScreen> createState() => _AdminScreenState();
}

class _AdminScreenState extends State<AdminScreen> {
  List<dynamic> _records = [];
  bool _loading = true;
  bool _backendOnline = false;
  int _subTab = 0; // 0 = Kurasi & Validasi, 1 = Pelatihan Ulang (Retrain)
  bool _onlyNeedsReview = false;
  bool _showAllQueue = false; // Batasi 3 item secara default

  // State dinamis engine & retraining dari backend
  String _modelVersion = 'v2.4-torch';
  String _targetWeights = 'weights_v2.5.pth';
  bool _isRetraining = false;
  int _currentEpoch = 0;
  int _totalEpochs = 50;
  double _currentLoss = 0.082;
  double _oldAccuracy = 94.8;
  double _newAccuracy = 94.8;
  Timer? _statusPollTimer;

  final List<Map<String, String>> _activityLogs = [
    {
      'title': 'Pipeline Sinkronisasi Aktif',
      'desc': 'Terhubung ke FastAPI Local Server & Storage',
      'time': 'Baru saja',
      'type': 'sync',
    },
  ];

  @override
  void initState() {
    super.initState();
    _loadData();
  }

  @override
  void dispose() {
    _statusPollTimer?.cancel();
    super.dispose();
  }

  Future<void> _loadData() async {
    setState(() => _loading = true);
    try {
      final data = await ApiService.getHistory();
      // Opsional: panggil endpoint status sistem jika sudah tersedia di ApiService
      // final status = await ApiService.getSystemStatus();
      if (mounted) {
        setState(() {
          _records = data;
          _backendOnline = true;
          if (_activityLogs.isEmpty) {
            _activityLogs.add({
              'title': 'Pipeline Sinkronisasi Aktif',
              'desc': 'Terhubung ke FastAPI Server (${data.length} rekaman dimuat)',
              'time': _formatNow(),
              'type': 'sync',
            });
          }
        });
      }
    } catch (_) {
      if (mounted) {
        setState(() => _backendOnline = false);
      }
    }
    if (mounted) setState(() => _loading = false);
  }

  String _formatNow() {
    final now = DateTime.now();
    return '${now.hour.toString().padLeft(2, '0')}:${now.minute.toString().padLeft(2, '0')}';
  }

  Future<void> _approveDirectly(Map<String, dynamic> item) async {
    final ok = await ApiService.verifyData(
      scanId: item['id'],
      species: item['species'],
      disease: item['disease'],
    );
    if (ok && mounted) {
      setState(() {
        _activityLogs.insert(0, {
          'title': 'Citra #${item['id']} Divalidasi',
          'desc': 'Label disetujui: ${item['disease']} • Disimpan ke dataset kurasi',
          'time': _formatNow(),
          'type': 'verify',
        });
      });
      _loadData();
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Label citra disetujui & masuk ke dataset terkurasi.'),
          backgroundColor: Color(0xFF15803D),
        ),
      );
    }
  }

  Future<void> _confirmAndReject(Map<String, dynamic> item) async {
    final confirm = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Tolak Citra Pemindaian?'),
        content: Text(
          'Citra #${item['id']} (${item['disease']}) akan ditandai ditolak/tidak valid dan tidak akan digunakan untuk pelatihan ulang model.',
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Batal')),
          FilledButton(
            style: FilledButton.styleFrom(backgroundColor: const Color(0xFFDC2626)),
            onPressed: () => Navigator.pop(ctx, true),
            child: const Text('Ya, Tolak Citra'),
          ),
        ],
      ),
    );

    if (confirm != true) return;

    // Panggil endpoint reject/delete di ApiService (sesuaikan nama method di api_service.dart kamu)
    final ok = await ApiService.rejectData(scanId: item['id']);
    if (ok && mounted) {
      setState(() {
        _activityLogs.insert(0, {
          'title': 'Citra #${item['id']} Ditolak',
          'desc': 'Dikeluarkan dari antrean kurasi (citra buram/non-daun)',
          'time': _formatNow(),
          'type': 'reject',
        });
      });
      _loadData();
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Citra ditolak dan dikecualikan dari dataset.'),
          backgroundColor: Color(0xFFDC2626),
        ),
      );
    }
  }

  void _showEditDialog(Map<String, dynamic> item) {
    final speciesCtrl = TextEditingController(text: item['species']);
    final diseaseCtrl = TextEditingController(text: item['disease']);

    showDialog(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Koreksi Label Citra'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            TextField(
              controller: speciesCtrl,
              decoration: const InputDecoration(labelText: 'Spesies Tanaman Terkoreksi'),
            ),
            const SizedBox(height: 10),
            TextField(
              controller: diseaseCtrl,
              decoration: const InputDecoration(labelText: 'Label Patogen / Penyakit Valid'),
            ),
          ],
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Batal')),
          FilledButton(
            style: FilledButton.styleFrom(backgroundColor: const Color(0xFF146C43)),
            onPressed: () async {
              final ok = await ApiService.verifyData(
                scanId: item['id'],
                species: speciesCtrl.text.trim(),
                disease: diseaseCtrl.text.trim(),
              );
              if (ctx.mounted) Navigator.pop(ctx);
              if (ok && mounted) {
                setState(() {
                  _activityLogs.insert(0, {
                    'title': 'Koreksi Label #${item['id']}',
                    'desc': 'Diperbarui ke ${diseaseCtrl.text.trim()} oleh Admin',
                    'time': _formatNow(),
                    'type': 'verify',
                  });
                });
                _loadData();
              }
            },
            child: const Text('Simpan Koreksi'),
          ),
        ],
      ),
    );
  }

  Future<void> _triggerBackendRetraining(int approvedCount) async {
    if (_isRetraining) return;

    if (approvedCount < 5) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Minimal dibutuhkan 5 sampel tervalidasi sebelum melatih ulang model.'),
          backgroundColor: Color(0xFFB45309),
        ),
      );
      return;
    }

    // Trigger endpoint async background worker di FastAPI
    final started = await ApiService.triggerRetrain(epochs: _totalEpochs);
    if (!started) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Gagal memulai training worker di server FastAPI.'),
            backgroundColor: Color(0xFFDC2626),
          ),
        );
      }
      return;
    }

    setState(() {
      _isRetraining = true;
      _currentEpoch = 1;
      _activityLogs.insert(0, {
        'title': 'Retraining Dimulai ($_totalEpochs Epochs)',
        'desc': 'Melatih ulang dengan $approvedCount sampel terkurasi di server',
        'time': _formatNow(),
        'type': 'retrain',
      });
    });

    // Polling progres training asli dari FastAPI tiap 2 detik
    _statusPollTimer?.cancel();
    _statusPollTimer = Timer.periodic(const Duration(seconds: 2), (timer) async {
      if (!mounted) {
        timer.cancel();
        return;
      }
      try {
        final status = await ApiService.getRetrainStatus();
        setState(() {
          _isRetraining = status['is_running'] == true;
          _currentEpoch = status['current_epoch'] ?? _currentEpoch;
          _totalEpochs = status['total_epochs'] ?? _totalEpochs;
          _currentLoss = (status['loss'] ?? _currentLoss).toDouble();
          _oldAccuracy = (status['old_acc'] ?? _oldAccuracy).toDouble();
          _newAccuracy = (status['new_acc'] ?? _newAccuracy).toDouble();

          if (!_isRetraining && _currentEpoch >= _totalEpochs) {
            timer.cancel();
            _modelVersion = status['new_version'] ?? 'v2.5-torch';
            _activityLogs.insert(0, {
              'title': 'Retraining Selesai ($_targetWeights)',
              'desc': 'Akurasi diperbarui menjadi ${_newAccuracy.toStringAsFixed(1)}%',
              'time': _formatNow(),
              'type': 'retrain',
            });
          }
        });
      } catch (_) {}
    });
  }

  @override
  Widget build(BuildContext context) {
    final activeRecords = _records.where((e) => e['status'] != 'rejected').toList();
    final int pendingCount = activeRecords.where((e) => e['verified_by_admin'] != true).length;
    final int approvedCount = activeRecords.where((e) => e['verified_by_admin'] == true).length;

    double avgConf = 0.0;
    if (activeRecords.isNotEmpty) {
      final sum = activeRecords.fold<double>(
        0.0,
        (prev, e) => prev + (double.tryParse('${e['disease_confidence'] ?? 0}') ?? 0.0),
      );
      avgConf = sum / activeRecords.length;
    }

    final Map<String, int> speciesCounts = {};
    for (final item in activeRecords) {
      final sp = (item['species'] ?? 'Unknown').toString();
      speciesCounts[sp] = (speciesCounts[sp] ?? 0) + 1;
    }

    final List<double> recentScores = activeRecords
        .take(7)
        .map((e) => double.tryParse('${e['disease_confidence'] ?? 0}') ?? 0.0)
        .toList()
        .reversed
        .toList();

    final List<dynamic> filteredQueue = _onlyNeedsReview
        ? activeRecords.where((e) => e['needs_admin_review'] == true || e['verified_by_admin'] != true).toList()
        : activeRecords;

    // Batasi tampilan maksimal 3 item kecuali admin menekan "Lihat Semua"
    final List<dynamic> displayedQueue =
        _showAllQueue ? filteredQueue : filteredQueue.take(3).toList();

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
              'Admin Dashboard',
              style: TextStyle(
                fontSize: 19,
                fontWeight: FontWeight.bold,
                color: Color(0xFF1E293B),
              ),
            ),
          ],
        ),
      ),
      body: RefreshIndicator(
        onRefresh: _loadData,
        child: ListView(
          padding: const EdgeInsets.fromLTRB(16, 12, 16, 28),
          children: [
            // 1. KARTU STATUS ENGINE & RINGKASAN METRIK DINAMIS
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
                      Row(
                        children: [
                          Icon(
                            Icons.circle,
                            size: 9,
                            color: _backendOnline ? const Color(0xFF198754) : const Color(0xFFDC2626),
                          ),
                          const SizedBox(width: 6),
                          Text(
                            _backendOnline ? 'LIVE BACKEND ACTIVE' : 'BACKEND OFFLINE',
                            style: TextStyle(
                              fontSize: 11,
                              fontWeight: FontWeight.w800,
                              letterSpacing: 0.8,
                              color: _backendOnline ? const Color(0xFF198754) : const Color(0xFFDC2626),
                            ),
                          ),
                        ],
                      ),
                      Container(
                        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 3),
                        decoration: BoxDecoration(
                          color: const Color(0xFFF1F5F9),
                          borderRadius: BorderRadius.circular(8),
                        ),
                        child: Text(
                          _modelVersion,
                          style: const TextStyle(fontSize: 11, fontWeight: FontWeight.w600, color: Color(0xFF475569)),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 6),
                  const Text(
                    'Hierarchical Router Engine',
                    style: TextStyle(fontSize: 19, fontWeight: FontWeight.bold, color: Color(0xFF1E293B)),
                  ),
                  const SizedBox(height: 2),
                  Text(
                    'FastAPI Async Worker • InceptionV3 + ResNeXt50',
                    style: TextStyle(fontSize: 12, color: Colors.grey.shade600),
                  ),
                  const SizedBox(height: 14),
                  Row(
                    children: [
                      _metricBox('Menunggu', '$pendingCount', const Color(0xFFDC2626)),
                      const SizedBox(width: 8),
                      _metricBox('Disetujui', '$approvedCount', const Color(0xFF1E293B)),
                      const SizedBox(width: 8),
                      _metricBox(
                        'Rata-rata Conf',
                        activeRecords.isEmpty ? '-' : '${avgConf.toStringAsFixed(1)}%',
                        const Color(0xFF15803D),
                      ),
                    ],
                  ),
                ],
              ),
            ),

            const SizedBox(height: 14),

            // 2. GRAFIK ANALITIK DASHBOARD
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
                  const Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      Text(
                        'Analitik Distribusi & Keyakinan Model',
                        style: TextStyle(fontSize: 14.5, fontWeight: FontWeight.bold, color: Color(0xFF1E293B)),
                      ),
                      Icon(Icons.insights, size: 18, color: Color(0xFF198754)),
                    ],
                  ),
                  const SizedBox(height: 4),
                  Text(
                    'Proporsi spesies terdeteksi & tren skor confidence lapangan',
                    style: TextStyle(fontSize: 11.5, color: Colors.grey.shade600),
                  ),
                  const SizedBox(height: 14),
                  if (speciesCounts.isEmpty)
                    Text('Belum ada data grafik — lakukan pemindaian terlebih dahulu.',
                        style: TextStyle(fontSize: 12, color: Colors.grey.shade500))
                  else
                    ...speciesCounts.entries.take(4).map((entry) {
                      final double ratio = entry.value / activeRecords.length;
                      return Padding(
                        padding: const EdgeInsets.only(bottom: 10),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              mainAxisAlignment: MainAxisAlignment.spaceBetween,
                              children: [
                                Text(entry.key, style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600)),
                                Text('${entry.value} citra (${(ratio * 100).toStringAsFixed(0)}%)',
                                    style: TextStyle(fontSize: 11.5, color: Colors.grey.shade700)),
                              ],
                            ),
                            const SizedBox(height: 4),
                            ClipRRect(
                              borderRadius: BorderRadius.circular(6),
                              child: LinearProgressIndicator(
                                value: ratio,
                                minHeight: 8,
                                backgroundColor: const Color(0xFFE2E8F0),
                                valueColor: const AlwaysStoppedAnimation<Color>(Color(0xFF198754)),
                              ),
                            ),
                          ],
                        ),
                      );
                    }),
                  if (recentScores.length >= 2) ...[
                    const Divider(height: 22),
                    const Text(
                      'Tren Confidence Pemindaian Terakhir (%)',
                      style: TextStyle(fontSize: 12, fontWeight: FontWeight.w600, color: Color(0xFF475569)),
                    ),
                    const SizedBox(height: 10),
                    SizedBox(
                      height: 85,
                      width: double.infinity,
                      child: CustomPaint(
                        painter: _ConfidenceLinePainter(scores: recentScores),
                      ),
                    ),
                  ],
                ],
              ),
            ),

            const SizedBox(height: 14),

            // 3. SEGMENTED TOGGLE
            Container(
              padding: const EdgeInsets.all(4),
              decoration: BoxDecoration(
                color: const Color(0xFFE2E8F0),
                borderRadius: BorderRadius.circular(12),
              ),
              child: Row(
                children: [
                  Expanded(
                    child: GestureDetector(
                      onTap: () => setState(() => _subTab = 0),
                      child: Container(
                        padding: const EdgeInsets.symmetric(vertical: 10),
                        decoration: BoxDecoration(
                          color: _subTab == 0 ? Colors.white : Colors.transparent,
                          borderRadius: BorderRadius.circular(9),
                        ),
                        child: Row(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            Icon(Icons.verified_outlined,
                                size: 16, color: _subTab == 0 ? const Color(0xFF146C43) : Colors.grey.shade700),
                            const SizedBox(width: 6),
                            Text(
                              'Kurasi & Validasi',
                              style: TextStyle(
                                fontSize: 12.5,
                                fontWeight: FontWeight.bold,
                                color: _subTab == 0 ? const Color(0xFF1E293B) : Colors.grey.shade700,
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                  Expanded(
                    child: GestureDetector(
                      onTap: () => setState(() => _subTab = 1),
                      child: Container(
                        padding: const EdgeInsets.symmetric(vertical: 10),
                        decoration: BoxDecoration(
                          color: _subTab == 1 ? Colors.white : Colors.transparent,
                          borderRadius: BorderRadius.circular(9),
                        ),
                        child: Row(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            Icon(Icons.model_training,
                                size: 16, color: _subTab == 1 ? const Color(0xFF146C43) : Colors.grey.shade700),
                            const SizedBox(width: 6),
                            Text(
                              'Pelatihan Ulang',
                              style: TextStyle(
                                fontSize: 12.5,
                                fontWeight: FontWeight.bold,
                                color: _subTab == 1 ? const Color(0xFF1E293B) : Colors.grey.shade700,
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                ],
              ),
            ),

            const SizedBox(height: 14),

            // 4. KONTEN BERDASARKAN SUB-TAB AKTIF
            if (_subTab == 0) ...[
              // Banner Sinkronisasi Basis Data Dinamis
              Container(
                padding: const EdgeInsets.all(14),
                decoration: BoxDecoration(
                  color: const Color(0xFFD1E7DD),
                  borderRadius: BorderRadius.circular(16),
                  border: Border.all(color: const Color(0xFFA3CFBB)),
                ),
                child: Column(
                  children: [
                    Row(
                      children: [
                        Container(
                          padding: const EdgeInsets.all(8),
                          decoration: BoxDecoration(
                            color: Colors.white,
                            borderRadius: BorderRadius.circular(10),
                          ),
                          child: const Icon(Icons.storage, color: Color(0xFF146C43), size: 22),
                        ),
                        const SizedBox(width: 12),
                        const Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                'Sinkronisasi Basis Data',
                                style: TextStyle(fontWeight: FontWeight.bold, fontSize: 14, color: Color(0xFF0F5132)),
                              ),
                              Text(
                                'Komit antrean validasi ke dataset pelatihan',
                                style: TextStyle(fontSize: 11.5, color: Color(0xFF146C43)),
                              ),
                            ],
                          ),
                        ),
                        Container(
                          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                          decoration: BoxDecoration(color: Colors.white, borderRadius: BorderRadius.circular(8)),
                          child: Text(
                            _backendOnline ? 'Async\nActive' : 'Offline',
                            textAlign: TextAlign.center,
                            style: const TextStyle(fontSize: 10, fontWeight: FontWeight.bold, color: Color(0xFF146C43)),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 12),
                    Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        Text('Total terkurasi: $approvedCount citra siap retrain',
                            style: const TextStyle(fontSize: 11.5, color: Color(0xFF0F5132))),
                        FilledButton.icon(
                          onPressed: _loadData,
                          style: FilledButton.styleFrom(
                            backgroundColor: const Color(0xFF146C43),
                            padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
                            minimumSize: Size.zero,
                          ),
                          icon: const Icon(Icons.cloud_upload_outlined, size: 16),
                          label: const Text('Sinkronkan', style: TextStyle(fontSize: 12)),
                        ),
                      ],
                    ),
                  ],
                ),
              ),

              const SizedBox(height: 16),

              // Header Antrean Validasi Citra + Filter
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Text(
                    'Antrean Validasi (${displayedQueue.length}/${filteredQueue.length})',
                    style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold, color: Color(0xFF1E293B)),
                  ),
                  TextButton.icon(
                    onPressed: () => setState(() => _onlyNeedsReview = !_onlyNeedsReview),
                    icon: Icon(Icons.tune,
                        size: 16, color: _onlyNeedsReview ? Colors.orange.shade800 : const Color(0xFF146C43)),
                    label: Text(
                      _onlyNeedsReview ? 'Belum Validasi' : 'Semua Data',
                      style: TextStyle(
                        fontSize: 12,
                        fontWeight: FontWeight.bold,
                        color: _onlyNeedsReview ? Colors.orange.shade800 : const Color(0xFF146C43),
                      ),
                    ),
                  ),
                ],
              ),

              if (_loading)
                const Center(child: Padding(padding: EdgeInsets.all(24), child: CircularProgressIndicator()))
              else if (displayedQueue.isEmpty)
                const Center(
                  child: Padding(
                    padding: EdgeInsets.all(24),
                    child: Text('Tidak ada antrean citra yang perlu divalidasi.'),
                  ),
                )
              else ...[
                ...displayedQueue.map((item) {
                  final double conf = double.tryParse('${item['disease_confidence'] ?? 0}') ?? 0.0;
                  final bool lowConf = conf < 80.0;
                  final bool verified = item['verified_by_admin'] == true;

                  return Container(
                    margin: const EdgeInsets.only(bottom: 12),
                    padding: const EdgeInsets.all(14),
                    decoration: BoxDecoration(
                      color: Colors.white,
                      borderRadius: BorderRadius.circular(16),
                      boxShadow: [
                        BoxShadow(
                          color: Colors.black.withOpacity(0.04),
                          blurRadius: 8,
                          offset: const Offset(0, 2),
                        ),
                      ],
                    ),
                    child: Column(
                      children: [
                        Row(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            ClipRRect(
                              borderRadius: BorderRadius.circular(10),
                              child: Image.network(
                                item['heatmap_url'] ?? '',
                                headers: ApiService.headers,
                                width: 72,
                                height: 72,
                                fit: BoxFit.cover,
                                errorBuilder: (_, __, ___) => Container(
                                  width: 72,
                                  height: 72,
                                  color: Colors.grey.shade200,
                                  child: const Icon(Icons.image),
                                ),
                              ),
                            ),
                            const SizedBox(width: 12),
                            Expanded(
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Row(
                                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                                    children: [
                                      Container(
                                        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                                        decoration: BoxDecoration(
                                          color: const Color(0xFFD1E7DD),
                                          borderRadius: BorderRadius.circular(6),
                                        ),
                                        child: Text(
                                          '${item['species']}',
                                          style: const TextStyle(
                                            fontSize: 11,
                                            fontWeight: FontWeight.bold,
                                            color: Color(0xFF0F5132),
                                          ),
                                        ),
                                      ),
                                      Text(
                                        '${item['timestamp'] ?? ''}'.split(' ').last,
                                        style: TextStyle(fontSize: 11, color: Colors.grey.shade500),
                                      ),
                                    ],
                                  ),
                                  const SizedBox(height: 5),
                                  Text(
                                    '${item['disease']}',
                                    style: const TextStyle(fontSize: 15, fontWeight: FontWeight.bold),
                                  ),
                                  const SizedBox(height: 2),
                                  Text(
                                    'AI Confidence: ${conf.toStringAsFixed(1)}% • ID: #${item['id']}',
                                    style: TextStyle(fontSize: 11.5, color: Colors.grey.shade600),
                                  ),
                                  const SizedBox(height: 5),
                                  Row(
                                    children: [
                                      Icon(
                                        verified
                                            ? Icons.verified
                                            : (lowConf ? Icons.warning_amber_rounded : Icons.check_circle_outline),
                                        size: 14,
                                        color: verified
                                            ? const Color(0xFF15803D)
                                            : (lowConf ? const Color(0xFFDC2626) : const Color(0xFF15803D)),
                                      ),
                                      const SizedBox(width: 4),
                                      Text(
                                        verified
                                            ? 'Terverifikasi Admin'
                                            : (lowConf ? 'Confidence Rendah (<80%)' : 'Valid Label'),
                                        style: TextStyle(
                                          fontSize: 11.5,
                                          fontWeight: FontWeight.w600,
                                          color: verified
                                              ? const Color(0xFF15803D)
                                              : (lowConf ? const Color(0xFFDC2626) : const Color(0xFF15803D)),
                                        ),
                                      ),
                                    ],
                                  ),
                                ],
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 12),
                        // 3 TOMBOL AKSI: TOLAK, KOREKSI, SETUJUI
                        Row(
                          children: [
                            OutlinedButton.icon(
                              onPressed: () => _confirmAndReject(item),
                              style: OutlinedButton.styleFrom(
                                foregroundColor: const Color(0xFFDC2626),
                                backgroundColor: const Color(0xFFFEF2F2),
                                side: const BorderSide(color: Color(0xFFFECACA)),
                                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 10),
                                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                              ),
                              icon: const Icon(Icons.close, size: 16),
                              label: const Text('Tolak', style: TextStyle(fontSize: 12, fontWeight: FontWeight.bold)),
                            ),
                            const SizedBox(width: 6),
                            Expanded(
                              child: OutlinedButton.icon(
                                onPressed: () => _showEditDialog(item),
                                style: OutlinedButton.styleFrom(
                                  foregroundColor: const Color(0xFFB45309),
                                  backgroundColor: const Color(0xFFFFFBEB),
                                  side: const BorderSide(color: Color(0xFFFDE68A)),
                                  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 10),
                                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                                ),
                                icon: const Icon(Icons.edit_outlined, size: 15),
                                label: const Text('Koreksi', style: TextStyle(fontSize: 12, fontWeight: FontWeight.bold)),
                              ),
                            ),
                            const SizedBox(width: 6),
                            Expanded(
                              child: FilledButton.icon(
                                onPressed: () => _approveDirectly(item),
                                style: FilledButton.styleFrom(
                                  backgroundColor: const Color(0xFF146C43),
                                  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 10),
                                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                                ),
                                icon: const Icon(Icons.check_circle_outline, size: 15),
                                label: const Text('Setujui', style: TextStyle(fontSize: 12, fontWeight: FontWeight.bold)),
                              ),
                            ),
                          ],
                        ),
                      ],
                    ),
                  );
                }),

                // Tombol Expand/Collapse jika data lebih dari 3
                if (filteredQueue.length > 3)
                  Center(
                    child: TextButton.icon(
                      onPressed: () => setState(() => _showAllQueue = !_showAllQueue),
                      icon: Icon(
                        _showAllQueue ? Icons.keyboard_arrow_up : Icons.keyboard_arrow_down,
                        color: const Color(0xFF146C43),
                      ),
                      label: Text(
                        _showAllQueue
                            ? 'Tampilkan Lebih Sedikit (3 Item)'
                            : 'Lihat Semua Antrean (${filteredQueue.length} Item)',
                        style: const TextStyle(fontWeight: FontWeight.bold, color: Color(0xFF146C43)),
                      ),
                    ),
                  ),
              ],
            ] else ...[
              // SUB-TAB 2: PELATIHAN ULANG (RETRAIN PIPELINE)
              Container(
                padding: const EdgeInsets.all(14),
                decoration: BoxDecoration(
                  color: const Color(0xFFEFF6FF),
                  borderRadius: BorderRadius.circular(14),
                  border: Border.all(color: const Color(0xFFBFDBFE)),
                ),
                child: const Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Icon(Icons.info_outline, color: Color(0xFF1D4ED8), size: 20),
                    SizedBox(width: 10),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            'Background Worker Engine',
                            style: TextStyle(fontWeight: FontWeight.bold, fontSize: 13, color: Color(0xFF1E3A8A)),
                          ),
                          SizedBox(height: 3),
                          Text(
                            'Proses pelatihan ulang berjalan asinkron di server FastAPI menggunakan citra terkurasi dengan validasi rollback otomatis.',
                            style: TextStyle(fontSize: 11.5, color: Color(0xFF1E40AF)),
                          ),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 12),

              // Kartu Konfigurasi Training
              Container(
                padding: const EdgeInsets.all(16),
                decoration: BoxDecoration(
                  color: Colors.white,
                  borderRadius: BorderRadius.circular(16),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        const Text(
                          'KONFIGURASI TRAINING',
                          style: TextStyle(fontSize: 10.5, fontWeight: FontWeight.bold, color: Colors.grey),
                        ),
                        Container(
                          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                          decoration: BoxDecoration(
                            color: const Color(0xFFD1E7DD),
                            borderRadius: BorderRadius.circular(6),
                          ),
                          child: Text(
                            '$_totalEpochs Epochs',
                            style: const TextStyle(fontSize: 11, fontWeight: FontWeight.bold, color: Color(0xFF0F5132)),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 4),
                    const Text(
                      'PyTorch Hierarchical Pipeline',
                      style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
                    ),
                    const Divider(height: 22),
                    Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text('Dataset Terkurasi', style: TextStyle(fontSize: 11, color: Colors.grey.shade600)),
                            Text('$approvedCount Sampel Valid',
                                style: const TextStyle(fontWeight: FontWeight.bold, fontSize: 14)),
                          ],
                        ),
                        Column(
                          crossAxisAlignment: CrossAxisAlignment.end,
                          children: [
                            Text('Target Weights', style: TextStyle(fontSize: 11, color: Colors.grey.shade600)),
                            Text(_targetWeights,
                                style: const TextStyle(fontWeight: FontWeight.bold, fontSize: 14)),
                          ],
                        ),
                      ],
                    ),
                    const SizedBox(height: 14),
                    SizedBox(
                      width: double.infinity,
                      child: FilledButton.icon(
                        onPressed: _isRetraining ? null : () => _triggerBackendRetraining(approvedCount),
                        style: FilledButton.styleFrom(
                          backgroundColor: const Color(0xFF146C43),
                          padding: const EdgeInsets.symmetric(vertical: 13),
                          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                        ),
                        icon: const Icon(Icons.play_circle_outline),
                        label: Text(
                          _isRetraining ? 'Pelatihan Berjalan di Server...' : 'Mulai Pelatihan Ulang (Retrain)',
                          style: const TextStyle(fontWeight: FontWeight.bold),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 12),

              // Status Background Loop Dinamis
              Container(
                padding: const EdgeInsets.all(16),
                decoration: BoxDecoration(
                  color: Colors.white,
                  borderRadius: BorderRadius.circular(16),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        const Text('Status Background Loop', style: TextStyle(fontWeight: FontWeight.bold, fontSize: 14)),
                        Text(
                          'Epoch $_currentEpoch / $_totalEpochs',
                          style: const TextStyle(fontSize: 12, fontWeight: FontWeight.bold, color: Color(0xFF146C43)),
                        ),
                      ],
                    ),
                    const SizedBox(height: 10),
                    ClipRRect(
                      borderRadius: BorderRadius.circular(6),
                      child: LinearProgressIndicator(
                        value: _totalEpochs > 0 ? (_currentEpoch / _totalEpochs) : 0,
                        minHeight: 8,
                        backgroundColor: const Color(0xFFE2E8F0),
                        valueColor: const AlwaysStoppedAnimation<Color>(Color(0xFF146C43)),
                      ),
                    ),
                    const SizedBox(height: 12),
                    Row(
                      children: [
                        _metricBox('Loss', _currentLoss.toStringAsFixed(3), const Color(0xFF1E293B)),
                        const SizedBox(width: 8),
                        _metricBox('Akurasi Lama', '${_oldAccuracy.toStringAsFixed(1)}%', Colors.grey.shade700),
                        const SizedBox(width: 8),
                        _metricBox('Akurasi Baru', '${_newAccuracy.toStringAsFixed(1)}%', const Color(0xFF15803D)),
                      ],
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 14),

              // Log Aktivitas Asinkron
              const Text('Log Aktivitas Asinkron', style: TextStyle(fontSize: 15, fontWeight: FontWeight.bold)),
              const SizedBox(height: 8),
              ..._activityLogs.map((log) => Card(
                    color: Colors.white,
                    elevation: 0.5,
                    margin: const EdgeInsets.only(bottom: 8),
                    child: ListTile(
                      leading: CircleAvatar(
                        backgroundColor: log['type'] == 'reject'
                            ? const Color(0xFFFEE2E2)
                            : const Color(0xFFD1E7DD),
                        child: Icon(
                          log['type'] == 'reject'
                              ? Icons.block
                              : (log['type'] == 'retrain' ? Icons.auto_awesome : Icons.check_circle_outline),
                          color: log['type'] == 'reject' ? const Color(0xFFDC2626) : const Color(0xFF146C43),
                          size: 20,
                        ),
                      ),
                      title: Text(log['title']!, style: const TextStyle(fontWeight: FontWeight.bold, fontSize: 13)),
                      subtitle: Text(log['desc']!, style: const TextStyle(fontSize: 11.5)),
                      trailing: Text(log['time']!, style: TextStyle(fontSize: 11, color: Colors.grey.shade500)),
                    ),
                  )),
            ],
          ],
        ),
      ),
    );
  }

  Widget _metricBox(String label, String value, Color valueColor) {
    return Expanded(
      child: Container(
        padding: const EdgeInsets.symmetric(vertical: 10, horizontal: 8),
        decoration: BoxDecoration(
          color: const Color(0xFFF8FAFC),
          borderRadius: BorderRadius.circular(12),
          border: Border.all(color: const Color(0xFFE2E8F0)),
        ),
        child: Column(
          children: [
            Text(label, style: TextStyle(fontSize: 11, color: Colors.grey.shade600)),
            const SizedBox(height: 4),
            Text(
              value,
              style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold, color: valueColor),
            ),
          ],
        ),
      ),
    );
  }
}

class _ConfidenceLinePainter extends CustomPainter {
  final List<double> scores;
  _ConfidenceLinePainter({required this.scores});

  @override
  void paint(Canvas canvas, Size size) {
    if (scores.length < 2) return;

    final gridPaint = Paint()
      ..color = const Color(0xFFE2E8F0)
      ..strokeWidth = 1;

    for (int i = 0; i <= 2; i++) {
      final y = size.height * (i / 2);
      canvas.drawLine(Offset(0, y), Offset(size.width, y), gridPaint);
    }

    final linePaint = Paint()
      ..color = const Color(0xFF146C43)
      ..strokeWidth = 2.5
      ..style = PaintingStyle.stroke;

    final fillPaint = Paint()
      ..shader = LinearGradient(
        begin: Alignment.topCenter,
        end: Alignment.bottomCenter,
        colors: [
          const Color(0xFF198754).withOpacity(0.25),
          const Color(0xFF198754).withOpacity(0.0),
        ],
      ).createShader(Rect.fromLTWH(0, 0, size.width, size.height));

    final dotPaint = Paint()..color = const Color(0xFF146C43);

    final path = Path();
    final fillPath = Path();
    final double stepX = size.width / (scores.length - 1);

    for (int i = 0; i < scores.length; i++) {
      final double x = i * stepX;
      final double norm = (scores[i].clamp(0.0, 100.0)) / 100.0;
      final double y = size.height - (norm * (size.height - 12)) - 6;

      if (i == 0) {
        path.moveTo(x, y);
        fillPath.moveTo(x, size.height);
        fillPath.lineTo(x, y);
      } else {
        path.lineTo(x, y);
        fillPath.lineTo(x, y);
      }
      canvas.drawCircle(Offset(x, y), 3.5, dotPaint);
    }

    fillPath.lineTo(size.width, size.height);
    fillPath.close();

    canvas.drawPath(fillPath, fillPaint);
    canvas.drawPath(path, linePaint);
  }

  @override
  bool shouldRepaint(covariant _ConfidenceLinePainter oldDelegate) => true;
}