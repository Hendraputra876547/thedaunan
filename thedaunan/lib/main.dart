import 'package:flutter/material.dart';
import 'pages/scan_screen.dart';
import 'pages/result_screen.dart';
import 'pages/admin_screen.dart';
import 'services/api_service.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const LeafDiseaseApp());
}

class LeafDiseaseApp extends StatelessWidget {
  const LeafDiseaseApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'THEDAUNAN',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF146C43)),
        scaffoldBackgroundColor: const Color(0xFFF6F8F7),
        useMaterial3: true,
      ),
      home: const HomeWrapper(),
    );
  }
}

class HomeWrapper extends StatefulWidget {
  const HomeWrapper({super.key});

  @override
  State<HomeWrapper> createState() => _HomeWrapperState();
}

class _HomeWrapperState extends State<HomeWrapper> {
  int _tabIndex = 0;

  // Variabel untuk Secret Trigger 10x Tap pada "THEDAUNAN"
  int _secretTapCount = 0;
  DateTime? _lastTapTime;
  static const String _adminPassword = 'admin123'; // Silakan ganti password sesuai keinginan

  final List<String> _pageTitles = const [
    'Pemindai',
    'Hasil Deteksi',
  ];

  void _handleSecretAdminTap() {
    final now = DateTime.now();

    if (_lastTapTime == null || now.difference(_lastTapTime!) > const Duration(milliseconds: 1500)) {
      _secretTapCount = 1;
    } else {
      _secretTapCount++;
    }
    _lastTapTime = now;

    if (_secretTapCount >= 7) {
      _secretTapCount = 0;
      _showAdminAuthDialog();
    }
  }

  void _showAdminAuthDialog() {
    final passCtrl = TextEditingController();
    bool obscureText = true;
    String? errorMsg;

    showDialog(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (context, setDialogState) {
          return AlertDialog(
            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(18)),
            title: const Row(
              children: [
                Icon(Icons.admin_panel_settings, color: Color(0xFF146C43)),
                SizedBox(width: 8),
                Text('Akses Admin', style: TextStyle(fontWeight: FontWeight.bold, fontSize: 18)),
              ],
            ),
            content: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  'Masukkan kata sandi administrator untuk membuka panel kurasi & retraining.',
                  style: TextStyle(fontSize: 12.5, color: Color(0xFF475569)),
                ),
                const SizedBox(height: 14),
                TextField(
                  controller: passCtrl,
                  obscureText: obscureText,
                  autofocus: true,
                  decoration: InputDecoration(
                    labelText: 'Kata Sandi Admin',
                    errorText: errorMsg,
                    border: OutlineInputBorder(borderRadius: BorderRadius.circular(12)),
                    suffixIcon: IconButton(
                      icon: Icon(obscureText ? Icons.visibility_off : Icons.visibility),
                      onPressed: () => setDialogState(() => obscureText = !obscureText),
                    ),
                  ),
                  onSubmitted: (_) {
                    if (passCtrl.text == _adminPassword) {
                      Navigator.pop(ctx);
                      _openAdminDashboard();
                    } else {
                      setDialogState(() => errorMsg = 'Kata sandi salah!');
                    }
                  },
                ),
              ],
            ),
            actions: [
              TextButton(
                onPressed: () => Navigator.pop(ctx),
                child: const Text('Batal'),
              ),
              FilledButton(
                style: FilledButton.styleFrom(backgroundColor: const Color(0xFF146C43)),
                onPressed: () {
                  if (passCtrl.text == _adminPassword) {
                    Navigator.pop(ctx);
                    _openAdminDashboard();
                  } else {
                    setDialogState(() => errorMsg = 'Kata sandi salah!');
                  }
                },
                child: const Text('Masuk'),
              ),
            ],
          );
        },
      ),
    );
  }

  void _openAdminDashboard() {
    Navigator.push(
      context,
      MaterialPageRoute(
        builder: (_) => const AdminScreen(),
      ),
    );
  }

  void _editServerUrl() {
    final ctrl = TextEditingController(text: ApiService.baseUrl);
    showDialog(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Konfigurasi Server Ngrok'),
        content: TextField(
          controller: ctrl,
          decoration: const InputDecoration(hintText: 'https://xxxx.ngrok-free.dev'),
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Batal')),
          FilledButton(
            onPressed: () {
              setState(() {
                ApiService.baseUrl = ctrl.text.trim().replaceAll(RegExp(r'/$'), '');
              });
              Navigator.pop(ctx);
            },
            child: const Text('Simpan'),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final List<Widget> screens = [
      const ScanScreen(),
      ResultScreen(
        onScanAgain: () => setState(() => _tabIndex = 0),
      ),
    ];

    return Scaffold(
      appBar: AppBar(
        backgroundColor: Colors.white,
        elevation: 0,
        centerTitle: true,
        title: GestureDetector(
          onTapDown: (_) => _handleSecretAdminTap(),
          behavior: HitTestBehavior.opaque,
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 6),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Text(
                  'THEDAUNAN',
                  style: TextStyle(
                    fontSize: 11,
                    fontWeight: FontWeight.w700,
                    letterSpacing: 1.5,
                    color: Color(0xFF198754),
                  ),
                ),
                const SizedBox(height: 2),
                Text(
                  _pageTitles[_tabIndex],
                  style: const TextStyle(
                    fontSize: 19,
                    fontWeight: FontWeight.bold,
                    color: Color(0xFF1E293B),
                  ),
                ),
              ],
            ),
          ),
        ),
        actions: [
          IconButton(
            icon: const Icon(Icons.settings_ethernet, color: Color(0xFF198754)),
            tooltip: 'Ubah URL Server',
            onPressed: _editServerUrl,
          ),
        ],
      ),
      body: screens[_tabIndex],
      bottomNavigationBar: NavigationBar(
        backgroundColor: Colors.white,
        indicatorColor: const Color(0xFFD1E7DD),
        selectedIndex: _tabIndex,
        onDestinationSelected: (idx) => setState(() => _tabIndex = idx),
        destinations: const [
          NavigationDestination(
            icon: Icon(Icons.camera_alt_outlined),
            selectedIcon: Icon(Icons.camera_alt, color: Color(0xFF146C43)),
            label: 'Pemindai',
          ),
          NavigationDestination(
            icon: Icon(Icons.assignment_outlined),
            selectedIcon: Icon(Icons.assignment, color: Color(0xFF146C43)),
            label: 'Hasil Deteksi',
          ),
        ],
      ),
    );
  }
}