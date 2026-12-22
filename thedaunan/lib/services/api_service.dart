
import 'dart:convert';
import 'dart:io';

import 'package:http/http.dart' as http;

class ApiService {
  // URL NGROK BACKEND
  static String baseUrl = 'https://settling-apply-duller.ngrok-free.dev';

  // Header untuk melewati halaman peringatan Ngrok
  static Map<String, String> get headers => {
        'ngrok-skip-browser-warning': 'true',
      };

  // ==========================================
  // 1. PREDIKSI PENYAKIT TANAMAN
  // ==========================================
  static Future<Map<String, dynamic>> predictDisease(
    File imageFile, {
    String? selectedSpecies,
  }) async {
    final uri = Uri.parse('$baseUrl/predict');

    final request = http.MultipartRequest('POST', uri);

    request.headers.addAll(headers);

    // Kirim pilihan spesies manual jika pengguna memilihnya (bukan otomatis)
    if (selectedSpecies != null && selectedSpecies.isNotEmpty) {
      request.fields['species'] = selectedSpecies;
    }

    request.files.add(
      await http.MultipartFile.fromPath(
        'file',
        imageFile.path,
      ),
    );

    final streamedRes = await request.send();
    final response = await http.Response.fromStream(streamedRes);

    if (response.statusCode == 200) {
      return jsonDecode(response.body) as Map<String, dynamic>;
    } else {
      throw Exception(
        'Gagal memproses citra (${response.statusCode}): ${response.body}',
      );
    }
  }

  // ==========================================
  // 2. MENGAMBIL RIWAYAT PEMINDAIAN
  // ==========================================
  static Future<List<dynamic>> getHistory() async {
    final res = await http.get(
      Uri.parse('$baseUrl/history'),
      headers: headers,
    );

    if (res.statusCode == 200) {
      final body = jsonDecode(res.body) as Map<String, dynamic>;

      return (body['data'] as List<dynamic>?) ?? [];
    }

    throw Exception(
      'Gagal mengambil data riwayat (${res.statusCode})',
    );
  }

  // ==========================================
  // 3. VERIFIKASI / APPROVE DATA
  // ==========================================
  static Future<bool> verifyData({
    required dynamic scanId,
    required String species,
    required String disease,
  }) async {
    try {
      final res = await http.post(
        Uri.parse('$baseUrl/admin/verify'),
        headers: {
          ...headers,
          'Content-Type': 'application/json',
        },
        body: jsonEncode({
          'scan_id': scanId.toString(),
          'verified_species': species,
          'verified_disease': disease,
        }),
      );

      return res.statusCode == 200;
    } catch (e) {
      return false;
    }
  }

  // ==========================================
  // 4. MENOLAK DATA
  // ==========================================
  static Future<bool> rejectData({
    required dynamic scanId,
  }) async {
    try {
      final res = await http.post(
        Uri.parse('$baseUrl/admin/reject'),
        headers: {
          ...headers,
          'Content-Type': 'application/json',
        },
        body: jsonEncode({
          'scan_id': scanId.toString(),
        }),
      );

      return res.statusCode == 200;
    } catch (e) {
      return false;
    }
  }

  // ==========================================
  // 5. MEMULAI PELATIHAN ULANG MODEL
  // ==========================================
  static Future<bool> triggerRetrain({
    required int epochs,
  }) async {
    try {
      final res = await http.post(
        Uri.parse('$baseUrl/admin/retrain'),
        headers: {
          ...headers,
          'Content-Type': 'application/json',
        },
        body: jsonEncode({
          'epochs': epochs,
        }),
      );

      return res.statusCode == 200;
    } catch (e) {
      return false;
    }
  }

  // ==========================================
  // 6. MENGAMBIL STATUS PELATIHAN ULANG
  // ==========================================
  static Future<Map<String, dynamic>> getRetrainStatus() async {
    final res = await http.get(
      Uri.parse('$baseUrl/admin/retrain/status'),
      headers: headers,
    );

    if (res.statusCode == 200) {
      return jsonDecode(res.body) as Map<String, dynamic>;
    }

    throw Exception(
      'Gagal mengambil status pelatihan ulang (${res.statusCode})',
    );
  }
}
