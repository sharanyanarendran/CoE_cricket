/**
 * AnalysisScreen — Polls backend job status and displays animated pipeline progress.
 */

import React, {useEffect, useState, useCallback} from 'react';
import {View, Text, StyleSheet, ActivityIndicator, Alert} from 'react-native';
import {SafeAreaView} from 'react-native-safe-area-context';
import {useRoute, useNavigation, RouteProp} from '@react-navigation/native';
import {NativeStackNavigationProp} from '@react-navigation/native-stack';
import {RootStackParamList} from '../navigation/types';
import {apiClient} from '../services/api';
import {JobStatusResponse} from '../types/contracts';
import {Colors, Spacing, Typography, BorderRadius} from '../theme';

type AnalysisRoute = RouteProp<RootStackParamList, 'Analysis'>;
type NavProp = NativeStackNavigationProp<RootStackParamList>;

const STAGE_LABELS: Record<string, string> = {
  QUEUED: 'Queued for Processing...',
  VALIDATING_VIDEO: 'Validating Video & Frame Format...',
  EXTRACTING_FRAMES: 'Extracting High-Speed Frames...',
  RECOGNIZING_SHOT: 'Evaluating Shot Classification...',
  ESTIMATING_POSE: 'Tracking COCO-17 Body Keypoints...',
  SEGMENTING_PHASES: 'Segmenting 5 Batting Phases...',
  CALCULATING_BIOMECHANICS: 'Computing 2D Joint Angles & Ratios...',
  ASSESSING_TECHNIQUE: 'Evaluating Posture Technique Rules...',
  GENERATING_FEEDBACK: 'Synthesizing AI Coaching Analysis...',
  COMPLETED: 'Analysis Complete!',
  ABSTAINED: 'Analysis Complete (Uncertain Prediction)',
  FAILED: 'Analysis Failed',
};

export default function AnalysisScreen() {
  const route = useRoute<AnalysisRoute>();
  const navigation = useNavigation<NavProp>();
  const {jobId} = route.params;
  const [jobStatus, setJobStatus] = useState<JobStatusResponse | null>(null);

  const handleProgress = useCallback((status: JobStatusResponse) => {
    setJobStatus(status);
  }, []);

  useEffect(() => {
    let cancelled = false;

    apiClient
      .pollJobUntilComplete(jobId, status => {
        if (!cancelled) handleProgress(status);
      })
      .then(result => {
        if (!cancelled) {
          navigation.replace('Results', {result});
        }
      })
      .catch((error: Error) => {
        if (!cancelled) {
          Alert.alert('Analysis Failed', error.message, [
            {text: 'Go Back', onPress: () => navigation.goBack()},
          ]);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [jobId, handleProgress, navigation]);

  const currentStage = jobStatus?.current_stage || 'QUEUED';
  const progress = jobStatus?.progress_pct || 0;

  return (
    <SafeAreaView style={styles.container}>
      <View style={styles.centerContainer}>
        <ActivityIndicator size="large" color={Colors.primary} />
        <Text style={styles.stageText}>{STAGE_LABELS[currentStage] || currentStage}</Text>
        <Text style={styles.jobIdText}>Job ID: {jobId.slice(0, 8)}...</Text>

        {/* Progress Bar */}
        <View style={styles.progressTrack}>
          <View style={[styles.progressFill, {width: `${progress}%`}]} />
        </View>
        <Text style={styles.progressNumber}>{Math.round(progress)}%</Text>

        {/* Inference Badge */}
        {jobStatus && (
          <View
            style={[
              styles.modeBadge,
              {
                backgroundColor:
                  jobStatus.inference_mode === 'MOCK'
                    ? Colors.modeMock
                    : Colors.modeProduction,
              },
            ]}>
            <Text style={styles.modeBadgeText}>{jobStatus.inference_mode} PIPELINE</Text>
          </View>
        )}

        {/* Persistence Notice */}
        <View style={styles.disclaimerBox}>
          <Text style={styles.disclaimerText}>
            ℹ️ {jobStatus?.persistence_disclaimer || 'In-memory job management active.'}
          </Text>
        </View>
      </View>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {flex: 1, backgroundColor: Colors.background},
  centerContainer: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    padding: Spacing.lg,
  },
  stageText: {
    fontSize: Typography.fontSizeLG,
    fontWeight: Typography.fontWeightSemibold,
    color: Colors.textPrimary,
    marginTop: Spacing.lg,
    textAlign: 'center',
  },
  jobIdText: {
    fontSize: Typography.fontSizeSM,
    color: Colors.textSecondary,
    marginTop: Spacing.xs,
  },
  progressTrack: {
    height: 10,
    width: '85%',
    backgroundColor: Colors.border,
    borderRadius: BorderRadius.round,
    overflow: 'hidden',
    marginTop: Spacing.xl,
  },
  progressFill: {
    height: '100%',
    backgroundColor: Colors.primary,
    borderRadius: BorderRadius.round,
  },
  progressNumber: {
    marginTop: Spacing.sm,
    fontSize: Typography.fontSizeMD,
    color: Colors.textSecondary,
    fontWeight: Typography.fontWeightMedium,
  },
  modeBadge: {
    marginTop: Spacing.xl,
    paddingHorizontal: Spacing.md,
    paddingVertical: Spacing.xs,
    borderRadius: BorderRadius.round,
  },
  modeBadgeText: {
    color: Colors.textOnPrimary,
    fontSize: Typography.fontSizeXS,
    fontWeight: Typography.fontWeightBold,
    letterSpacing: 0.5,
  },
  disclaimerBox: {
    marginTop: Spacing.xxl,
    padding: Spacing.md,
    backgroundColor: '#FFFDE7',
    borderRadius: BorderRadius.md,
    borderWidth: 1,
    borderColor: '#FFF59D',
  },
  disclaimerText: {
    fontSize: Typography.fontSizeXS,
    color: '#F57F17',
    textAlign: 'center',
    lineHeight: 16,
  },
});

