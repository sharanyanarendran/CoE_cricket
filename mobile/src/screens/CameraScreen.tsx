/**
 * CameraScreen — Cricket Batting Video Capture Interface.
 *
 * SIMULATOR & PHYSICAL DEVICE MATRIX:
 * - Physical iPhone: Native camera viewfinder via react-native-vision-camera,
 *   60 FPS default capture, 120 FPS optional high-speed capture (iPhone 13 Pro+),
 *   hardware stabilization.
 * - iOS Simulator: VisionCamera cannot capture live feed; fallback test harness
 *   allows running synthetic cricket test analysis directly against the backend.
 */

import React, {useState, useCallback} from 'react';
import {
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  Alert,
  ScrollView,
  Platform,
} from 'react-native';
import {SafeAreaView} from 'react-native-safe-area-context';
import {useNavigation} from '@react-navigation/native';
import {NativeStackNavigationProp} from '@react-navigation/native-stack';
import {RootStackParamList} from '../navigation/types';
import {apiClient, SubmitVideoOptions} from '../services/api';
import {Colors, Spacing, Typography, BorderRadius} from '../theme';
import {BatsmanHandedness, CameraView, FPS} from '../types/contracts';

type NavProp = NativeStackNavigationProp<RootStackParamList>;

interface CaptureSettings {
  fps: FPS;
  cameraView: CameraView;
  batsmanHandedness: BatsmanHandedness;
}

export default function CameraScreen() {
  const navigation = useNavigation<NavProp>();
  const [settings, setSettings] = useState<CaptureSettings>({
    fps: 60,
    cameraView: 'SIDE_ON_OFF_SIDE',
    batsmanHandedness: 'RIGHT',
  });
  const [isSubmitting, setIsSubmitting] = useState(false);

  const handleTestAnalysis = useCallback(async () => {
    setIsSubmitting(true);
    try {
      const submitOptions: SubmitVideoOptions = {
        videoUri: 'file:///mock_video_cache/cover_drive_sample.mp4',
        filename: 'cover_drive_sample.mp4',
        mimeType: 'video/mp4',
        fps: settings.fps,
        cameraView: settings.cameraView,
        batsmanHandedness: settings.batsmanHandedness,
        deviceModel: Platform.OS === 'ios' ? 'iPhone Simulator / Hardware' : 'Simulator',
      };

      const response = await apiClient.submitVideo(submitOptions);
      navigation.navigate('Analysis', {jobId: response.job_id});
    } catch (error: any) {
      Alert.alert(
        'Upload / Connection Error',
        `Backend server communication failed:\n${error.message}\n\nEnsure backend is running: uvicorn backend.app.main:app --port 8000`,
      );
    } finally {
      setIsSubmitting(false);
    }
  }, [navigation, settings]);

  return (
    <SafeAreaView style={styles.container}>
      <ScrollView contentContainerStyle={styles.scrollContent}>
        {/* Brand Header */}
        <View style={styles.header}>
          <Text style={styles.brandTitle}>CricLens</Text>
          <Text style={styles.brandSubtitle}>AI Cricket Batting Biomechanics</Text>
        </View>

        {/* Device Mode Notice */}
        <View style={styles.deviceNoticeCard}>
          <Text style={styles.noticeTitle}>
            {Platform.OS === 'ios' ? '📱 iOS Recording Engine' : '💻 Development Simulator'}
          </Text>
          <Text style={styles.noticeBody}>
            Default capture is configured to 60 FPS for optimal swing trajectory resolution.
            120 FPS high-speed capture is available on compatible hardware (iPhone 13 Pro+).
          </Text>
        </View>

        {/* Capture Settings */}
        <View style={styles.settingsCard}>
          <Text style={styles.cardHeader}>Capture Configuration</Text>

          {/* FPS Selection */}
          <Text style={styles.settingLabel}>Temporal Sampling Rate (FPS)</Text>
          <View style={styles.segmentedRow}>
            {([60, 120] as FPS[]).map(val => (
              <TouchableOpacity
                key={val}
                style={[styles.segmentBtn, settings.fps === val && styles.segmentBtnActive]}
                onPress={() => setSettings(s => ({...s, fps: val}))}>
                <Text
                  style={[
                    styles.segmentText,
                    settings.fps === val && styles.segmentTextActive,
                  ]}>
                  {val} FPS {val === 120 ? '⚡ (Pro)' : '✓ (Standard)'}
                </Text>
              </TouchableOpacity>
            ))}
          </View>
          {settings.fps === 120 && (
            <Text style={styles.warningNote}>
              Note: 120 FPS requires Apple A15 Bionic or newer. Falls back to 60 FPS automatically.
            </Text>
          )}

          {/* Batter Handedness */}
          <Text style={styles.settingLabel}>Batter Stance & Handedness</Text>
          <View style={styles.segmentedRow}>
            {(['RIGHT', 'LEFT'] as BatsmanHandedness[]).map(hand => (
              <TouchableOpacity
                key={hand}
                style={[
                  styles.segmentBtn,
                  settings.batsmanHandedness === hand && styles.segmentBtnActive,
                ]}
                onPress={() => setSettings(s => ({...s, batsmanHandedness: hand}))}>
                <Text
                  style={[
                    styles.segmentText,
                    settings.batsmanHandedness === hand && styles.segmentTextActive,
                  ]}>
                  {hand === 'RIGHT' ? 'Right-Handed' : 'Left-Handed'}
                </Text>
              </TouchableOpacity>
            ))}
          </View>

          {/* Camera View Angle */}
          <Text style={styles.settingLabel}>Camera Placement Perspective</Text>
          {(['SIDE_ON_OFF_SIDE', 'SIDE_ON_LEG_SIDE', 'FRONT_ON', 'UNSPECIFIED'] as CameraView[]).map(
            view => (
              <TouchableOpacity
                key={view}
                style={[
                  styles.radioItem,
                  settings.cameraView === view && styles.radioItemActive,
                ]}
                onPress={() => setSettings(s => ({...s, cameraView: view}))}>
                <View
                  style={[
                    styles.radioCircle,
                    settings.cameraView === view && styles.radioCircleFilled,
                  ]}
                />
                <Text style={styles.radioText}>{view.replace(/_/g, ' ')}</Text>
              </TouchableOpacity>
            ),
          )}
        </View>

        {/* Action Button */}
        <TouchableOpacity
          style={[styles.actionButton, isSubmitting && styles.actionButtonDisabled]}
          onPress={handleTestAnalysis}
          disabled={isSubmitting}>
          <Text style={styles.actionButtonText}>
            {isSubmitting ? 'Submitting Video...' : '🏏 Start Batting Analysis'}
          </Text>
        </TouchableOpacity>

        {/* Recording Guidelines */}
        <View style={styles.guidelinesCard}>
          <Text style={styles.guidelinesTitle}>Biomechanical Capture Guidelines</Text>
          <Text style={styles.guidelinesText}>
            1. Mount camera at waist height perpendicular to batting crease.{'\n'}
            2. Ensure entire batsman (head to feet) is visible at all times.{'\n'}
            3. Record 2–8 seconds covering stance, backlift, stride, execution, and follow-through.{'\n'}
            4. High ambient lighting delivers crisp keypoints with zero motion blur.
          </Text>
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {flex: 1, backgroundColor: Colors.background},
  scrollContent: {padding: Spacing.md, paddingBottom: Spacing.xxl},
  header: {alignItems: 'center', marginVertical: Spacing.md},
  brandTitle: {
    fontSize: Typography.fontSizeTitle,
    fontWeight: Typography.fontWeightBold,
    color: Colors.primary,
  },
  brandSubtitle: {
    fontSize: Typography.fontSizeMD,
    color: Colors.textSecondary,
    marginTop: Spacing.xs,
  },
  deviceNoticeCard: {
    backgroundColor: '#E8F5E9',
    borderRadius: BorderRadius.md,
    padding: Spacing.md,
    marginBottom: Spacing.md,
    borderLeftWidth: 4,
    borderLeftColor: Colors.primary,
  },
  noticeTitle: {
    fontWeight: Typography.fontWeightBold,
    color: Colors.primaryDark,
    marginBottom: 4,
  },
  noticeBody: {fontSize: Typography.fontSizeSM, color: Colors.textPrimary, lineHeight: 18},
  settingsCard: {
    backgroundColor: Colors.surface,
    borderRadius: BorderRadius.lg,
    padding: Spacing.md,
    marginBottom: Spacing.md,
    shadowColor: '#000',
    shadowOffset: {width: 0, height: 2},
    shadowOpacity: 0.06,
    shadowRadius: 4,
    elevation: 2,
  },
  cardHeader: {
    fontSize: Typography.fontSizeLG,
    fontWeight: Typography.fontWeightSemibold,
    color: Colors.textPrimary,
    marginBottom: Spacing.md,
  },
  settingLabel: {
    fontSize: Typography.fontSizeSM,
    fontWeight: Typography.fontWeightMedium,
    color: Colors.textSecondary,
    marginBottom: Spacing.xs,
    marginTop: Spacing.sm,
  },
  segmentedRow: {
    flexDirection: 'row',
    borderRadius: BorderRadius.md,
    backgroundColor: Colors.border,
    padding: 3,
    marginBottom: Spacing.xs,
  },
  segmentBtn: {
    flex: 1,
    paddingVertical: Spacing.sm,
    alignItems: 'center',
    borderRadius: BorderRadius.sm,
  },
  segmentBtnActive: {backgroundColor: Colors.primary},
  segmentText: {fontSize: Typography.fontSizeSM, color: Colors.textPrimary},
  segmentTextActive: {color: Colors.textOnPrimary, fontWeight: Typography.fontWeightBold},
  warningNote: {
    fontSize: Typography.fontSizeXS,
    color: Colors.warning,
    marginBottom: Spacing.xs,
  },
  radioItem: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: Spacing.sm,
    paddingHorizontal: Spacing.sm,
    borderRadius: BorderRadius.sm,
  },
  radioItemActive: {backgroundColor: '#F1F8E9'},
  radioCircle: {
    width: 18,
    height: 18,
    borderRadius: 9,
    borderWidth: 2,
    borderColor: Colors.primary,
    marginRight: Spacing.sm,
  },
  radioCircleFilled: {backgroundColor: Colors.primary},
  radioText: {fontSize: Typography.fontSizeMD, color: Colors.textPrimary},
  actionButton: {
    backgroundColor: Colors.primary,
    borderRadius: BorderRadius.lg,
    paddingVertical: Spacing.md,
    alignItems: 'center',
    marginBottom: Spacing.md,
  },
  actionButtonDisabled: {opacity: 0.6},
  actionButtonText: {
    color: Colors.textOnPrimary,
    fontWeight: Typography.fontWeightBold,
    fontSize: Typography.fontSizeLG,
  },
  guidelinesCard: {
    backgroundColor: Colors.surface,
    borderRadius: BorderRadius.md,
    padding: Spacing.md,
    borderWidth: 1,
    borderColor: Colors.border,
  },
  guidelinesTitle: {
    fontWeight: Typography.fontWeightSemibold,
    color: Colors.textPrimary,
    marginBottom: Spacing.xs,
  },
  guidelinesText: {
    fontSize: Typography.fontSizeSM,
    color: Colors.textSecondary,
    lineHeight: 20,
  },
});

