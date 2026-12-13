import 'package:flutter_test/flutter_test.dart';

import 'package:wasl_mobile/wasl_engine.dart';

void main() {
  test('isUrdu follows the evaluation script-share rule', () {
    expect(isUrdu('پاکستان کا دارالحکومت کیا ہے؟'), isTrue);
    expect(isUrdu('What is the capital of Pakistan?'), isFalse);
    expect(isUrdu(''), isFalse);
  });
}
