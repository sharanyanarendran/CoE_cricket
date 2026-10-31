/**
 * SettingsScreen — Application and network configuration.
 */

import React from 'react';
import {View, Text, StyleSheet} from 'react-native';
import {SafeAreaView} from 'react-native-safe-area-context';
import {Colors, Spacing, Typography} from '../theme';

export default function SettingsScreen() {
  return (
    <SafeAreaView style={styles.container}>
      <View style={styles.content}>
        <Text style={styles.title}>System Settings</Text>

        <View style={styles.row}>
          <Text style={styles.label}>Backend Host URL:</Text>
          <Text style={styles.value}>http://localhost:8000</Text>
        </View>

        <View style={styles.row}>
          <Text style={styles.label}>Default Frame Rate:</Text>
          <Text style={styles.value}>60 FPS (Hardware 120 FPS available)</Text>
        </View>

        <View style={styles.row}>
          <Text style={styles.label}>AI Inference Execution:</Text>
          <Text style={styles.value}>Server-side Orchestrator</Text>
        </View>

        <View style={styles.securityBox}>
          <Text style={styles.securityTitle}>🔒 Security & Architecture Boundary</Text>
          <Text style={styles.securityText}>
            • The mobile app connects strictly via typed contracts.{'\n'}
            • Google Gemini API keys are never stored on client devices.{'\n'}
            • No machine learning model weights or raw ML dependencies are bundled in this app.
          </Text>
        </View>
      </View>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {flex: 1, backgroundColor: Colors.background},
  content: {flex: 1, padding: Spacing.lg},
  title: {fontSize: Typography.fontSizeXL, fontWeight: Typography.fontWeightBold, color: Colors.primaryDark, marginBottom: Spacing.lg},
  row: {marginBottom: Spacing.md},
  label: {fontSize: Typography.fontSizeSM, color: Colors.textSecondary},
  value: {fontSize: Typography.fontSizeMD, color: Colors.textPrimary, fontWeight: Typography.fontWeightMedium, marginTop: 2},
  securityBox: {marginTop: Spacing.xl, padding: Spacing.md, backgroundColor: '#E8EAF6', borderRadius: 8},
  securityTitle: {fontSize: Typography.fontSizeSM, fontWeight: Typography.fontWeightBold, color: '#283593', marginBottom: 4},
  securityText: {fontSize: Typography.fontSizeXS, color: '#1A237E', lineHeight: 18},
});

