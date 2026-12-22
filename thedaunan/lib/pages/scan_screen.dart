import 'dart:io';
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import '../services/api_service.dart';
import 'result_screen.dart';

class ScanScreen extends StatefulWidget {
  const ScanScreen({super.key});

  @override
  State<ScanScreen> createState() => _ScanScreenState();
}

class _ScanScreenState extends State<ScanScreen> with WidgetsBindingObserver {
  CameraController? _cameraController;
  List<CameraDescription> _cameras = [];
  int _selectedCameraIdx = 0;
  bool _isCameraReady = false;
  bool _isInitializingCamera = false; 
  bool _isFlashOn = false;
  bool _isProcessing = false;
  final ImagePicker _picker = ImagePicker();
  String? _selectedSpecies;
  static const List<Map<String, String?>> _speciesOptions = [
  {'label': 'Otomatis', 'value': null},
  {'label': 'Tomat', 'value': 'Tomato'},
  {'label': 'Kentang', 'value': 'Potato'},
  {'label': 'Jagung', 'value': 'Corn (maize)'},
  {'label': 'Apel', 'value': 'Apple'},
  {'label': 'Anggur', 'value': 'Grape'},
  {'label': 'Paprika', 'value': 'Pepper, bell'},
  {'label': 'Stroberi', 'value': 'Strawberry'},
  {'label': 'Ceri', 'value': 'Cherry'},
  {'label': 'Persik', 'value': 'Peach'},
];

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _initCamera();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _cameraController?.dispose();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.inactive || state == AppLifecycleState.paused) {
      if (_cameraController != null) {
        final controller = _cameraController;
        _cameraController = null;
        if (mounted) setState(() => _isCameraReady = false);
        controller?.dispose();
      }
    } else if (state == AppLifecycleState.resumed) {
      if (_cameras.isNotEmpty && !_isCameraReady && !_isInitializingCamera) {
        _setupCameraController(_cameras[_selectedCameraIdx]);
      }
    }
  }

  Future<void> _initCamera() async {
    try {
      _cameras = await availableCameras();
      if (_cameras.isNotEmpty) {
        await _setupCameraController(_cameras[_selectedCameraIdx]);
      }
    } catch (e) {
      debugPrint('Kamera gagal dimuat: $e');
    }
  }

  Future<void> _setupCameraController(CameraDescription cameraDesc) async {
    if (_isInitializingCamera) return;
    _isInitializingCamera = true;

    try {
      final prevController = _cameraController;
      _cameraController = null;
      if (mounted) setState(() => _isCameraReady = false);
      await prevController?.dispose();

      // Beri jeda singkat agar hardware kamera Xiaomi selesai melepas sesi lama
      await Future.delayed(const Duration(milliseconds: 200));

      final newController = CameraController(
        cameraDesc,
        ResolutionPreset.medium, // Lebih stabil di Xiaomi/HyperOS
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.jpeg,
      );

      await newController.initialize();
      if (!mounted) {
        await newController.dispose();
        return;
      }

      _cameraController = newController;
      setState(() {
        _isCameraReady = true;
        _isFlashOn = false;
      });
    } catch (e) {
      debugPrint('Error inisialisasi kamera: $e');
    } finally {
      _isInitializingCamera = false;
    }
  }

  Future<void> _toggleFlash() async {
    if (_cameraController == null || !_isCameraReady) return;
    _isFlashOn = !_isFlashOn;
    await _cameraController!.setFlashMode(_isFlashOn ? FlashMode.torch : FlashMode.off);
    setState(() {});
  }

  Future<void> _switchCamera() async {
    if (_cameras.length < 2) return;
    _selectedCameraIdx = (_selectedCameraIdx + 1) % _cameras.length;
    setState(() => _isCameraReady = false);
    await _setupCameraController(_cameras[_selectedCameraIdx]);
  }

  Future<void> _captureAndScan() async {
    if (_cameraController == null || !_isCameraReady || _isProcessing) return;
    setState(() => _isProcessing = true);

    try {
      final XFile photo = await _cameraController!.takePicture();
      if (_isFlashOn) {
        await _cameraController!.setFlashMode(FlashMode.off);
        _isFlashOn = false;
      }
      await _sendToBackend(File(photo.path));
    } catch (e) {
      _showError('Gagal mengambil foto: $e');
      if (mounted) setState(() => _isProcessing = false);
    }
  }

  Future<void> _pickFromGallery() async {
    if (_isProcessing) return;
    final picked = await _picker.pickImage(source: ImageSource.gallery, imageQuality: 90);
    if (picked != null) {
      setState(() => _isProcessing = true);
      await _sendToBackend(File(picked.path));
    }
  }

  Future<void> _sendToBackend(File imageFile) async {
    try {
      final result = await ApiService.predictDisease(
        imageFile,
        selectedSpecies: _selectedSpecies,
      );
      if (!mounted) return;
      await Navigator.push(
        context,
        MaterialPageRoute(
          builder: (_) => ResultScreen(result: result, localImage: imageFile),
        ),
      );
    } catch (e) {
      _showError('Error analisis: $e');
    } finally {
      if (mounted) setState(() => _isProcessing = false);
    }
  }

  void _showError(String msg) {
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text(msg), backgroundColor: Colors.red.shade700),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Stack(
      fit: StackFit.expand,
      children: [
        // 1. FULL-SCREEN LIVE CAMERA PREVIEW
        Container(color: Colors.black),
        if (_isCameraReady &&
            _cameraController != null &&
            _cameraController!.value.isInitialized &&
            _cameraController!.value.previewSize != null)
          FittedBox(
            fit: BoxFit.cover,
            child: SizedBox(
              width: _cameraController!.value.previewSize!.height,
              height: _cameraController!.value.previewSize!.width,
              child: CameraPreview(_cameraController!),
            ),
          )
        else
          const Center(
            child: CircularProgressIndicator(color: Color(0xFF76FF03)),
          ),

        // 2. FLOATING KONTROL FLASH & SWITCH KAMERA (POJOK KANAN ATAS)
        Positioned(
          top: 16,
          right: 16,
          child: Row(
            children: [
              _circleIconBtn(
                icon: _isFlashOn ? Icons.flash_on : Icons.flash_off,
                onTap: _toggleFlash,
              ),
              const SizedBox(width: 10),
              _circleIconBtn(
                icon: Icons.cameraswitch_outlined,
                onTap: _switchCamera,
              ),
            ],
          ),
        ),
        Positioned(
          top: 16,
          left: 16,
          right: 112,
          child: Container(
            height: 40,
            padding: const EdgeInsets.symmetric(horizontal: 12),
            decoration: BoxDecoration(
              color: Colors.black.withOpacity(0.55),
              borderRadius: BorderRadius.circular(20),
              border: Border.all(color: Colors.white.withOpacity(0.25)),
            ),
            child: DropdownButtonHideUnderline(
              child: DropdownButton<String?>(
                value: _selectedSpecies,
                dropdownColor: const Color(0xFF1E293B),
                icon: const Icon(Icons.keyboard_arrow_down, color: Colors.white, size: 20),
                isExpanded: true,
                style: const TextStyle(color: Colors.white, fontSize: 12.5, fontWeight: FontWeight.w600),
                items: _speciesOptions.map((opt) {
                  return DropdownMenuItem<String?>(
                    value: opt['value'],
                    child: Text(
                      opt['value'] == null ? 'Tanaman: Otomatis' : 'Tanaman: ${opt['label']}',
                      overflow: TextOverflow.ellipsis,
                    ),
                  );
                }).toList(),
                onChanged: _isProcessing
                    ? null
                    : (val) => setState(() => _selectedSpecies = val),
              ),
            ),
          ),
        ),

        // 3. BINGKAI FOKUS SCANNER DI TENGAH (SEDIKIT NAIK AGAR TIDAK KETUTUP SHUTTER)
        Positioned.fill(
          bottom: 130,
          child: Center(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Container(
                  width: 250,
                  height: 250,
                  decoration: BoxDecoration(
                    border: Border.all(
                      color: const Color(0xFF76FF03).withOpacity(0.6),
                      width: 1.5,
                    ),
                    borderRadius: BorderRadius.circular(22),
                  ),
                  child: Stack(
                    children: [
                      _cornerDot(top: 10, left: 10),
                      _cornerDot(top: 10, right: 10),
                      _cornerDot(bottom: 10, left: 10),
                      _cornerDot(bottom: 10, right: 10),
                      const Center(
                        child: Icon(Icons.add, color: Color(0xFF76FF03), size: 36),
                      ),
                    ],
                  ),
                ),
                const SizedBox(height: 14),
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 7),
                  decoration: BoxDecoration(
                    color: Colors.black.withOpacity(0.6),
                    borderRadius: BorderRadius.circular(20),
                  ),
                  child: const Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Icon(Icons.crop_free, color: Color(0xFF76FF03), size: 15),
                      SizedBox(width: 6),
                      Text(
                        'Posisikan helai daun di tengah bingkai',
                        style: TextStyle(
                          color: Colors.white,
                          fontSize: 12,
                          fontWeight: FontWeight.w500,
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ),

        // 4. FLOATING PANEL BAWAH + GRADIENT GELAP AGAR KONTRAS
        Positioned(
          left: 0,
          right: 0,
          bottom: 0,
          child: Container(
            padding: const EdgeInsets.fromLTRB(28, 36, 28, 22),
            decoration: BoxDecoration(
              gradient: LinearGradient(
                begin: Alignment.bottomCenter,
                end: Alignment.topCenter,
                colors: [
                  Colors.black.withOpacity(0.8),
                  Colors.black.withOpacity(0.45),
                  Colors.transparent,
                ],
              ),
            ),
            child: Stack(
              alignment: Alignment.center,
              children: [
                // Tombol Galeri Floating di Kiri
                Align(
                  alignment: Alignment.centerLeft,
                  child: GestureDetector(
                    onTap: _isProcessing ? null : _pickFromGallery,
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Container(
                          width: 50,
                          height: 50,
                          decoration: BoxDecoration(
                            color: Colors.white.withOpacity(0.2),
                            shape: BoxShape.circle,
                            border: Border.all(color: Colors.white.withOpacity(0.6), width: 1.5),
                          ),
                          child: const Icon(Icons.photo_library_outlined, color: Colors.white, size: 22),
                        ),
                        const SizedBox(height: 6),
                        const Text(
                          'Galeri',
                          style: TextStyle(
                            fontSize: 12,
                            fontWeight: FontWeight.w600,
                            color: Colors.white,
                          ),
                        ),
                      ],
                    ),
                  ),
                ),

                // Tombol Shutter Kamera Utama Floating di Tengah
                GestureDetector(
                  onTap: _isProcessing ? null : _captureAndScan,
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Container(
                        width: 76,
                        height: 76,
                        padding: const EdgeInsets.all(4),
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          border: Border.all(color: Colors.white, width: 3),
                        ),
                        child: Container(
                          decoration: const BoxDecoration(
                            color: Color(0xFF198754),
                            shape: BoxShape.circle,
                          ),
                          child: const Icon(Icons.camera_alt_outlined, color: Colors.white, size: 32),
                        ),
                      ),
                      const SizedBox(height: 6),
                      const Text(
                        'Pindai Daun',
                        style: TextStyle(
                          fontSize: 13,
                          fontWeight: FontWeight.bold,
                          color: Colors.white,
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ),

        // 5. LOADING OVERLAY SAAT INFERENSI
        if (_isProcessing)
          Container(
            color: Colors.black.withOpacity(0.7),
            child: const Center(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  CircularProgressIndicator(color: Color(0xFF76FF03)),
                  SizedBox(height: 14),
                  Text(
                    'Menganalisis Model & Grad-CAM...',
                    style: TextStyle(color: Colors.white, fontWeight: FontWeight.w600),
                  ),
                ],
              ),
            ),
          ),
      ],
    );
  }

  Widget _circleIconBtn({required IconData icon, required VoidCallback onTap}) {
    return GestureDetector(
      onTap: onTap,
      child: Container(
        width: 40,
        height: 40,
        decoration: BoxDecoration(
          color: Colors.black.withOpacity(0.55),
          shape: BoxShape.circle,
          border: Border.all(color: Colors.white.withOpacity(0.25)),
        ),
        child: Icon(icon, color: Colors.white, size: 20),
      ),
    );
  }

  Widget _cornerDot({double? top, double? bottom, double? left, double? right}) {
    return Positioned(
      top: top,
      bottom: bottom,
      left: left,
      right: right,
      child: Container(
        width: 12,
        height: 12,
        decoration: BoxDecoration(
          color: const Color(0xFF76FF03),
          borderRadius: BorderRadius.circular(3),
        ),
      ),
    );
  }
}