/**
 * ResultsScreen — Displays complete batting analysis results.
 * Rigorously displays:
 * - Shot classification with coverage status
 * - Explicit ABSTAIN banner when triggered
 * - 5-Phase temporal segmentation with proxy contact disclaimer
 * - 2D biomechanical angles & ratios with projection disclaimer
 * - Technique assessment with UNVALIDATED status and source tracking
 * - Gemini feedback card or deterministic fallback badge
 */

import React from 'react';
import {
  View,
  Text,
  StyleSheet,
  ScrollView,
  TouchableOpacity,
} from 'react-native';
import {SafeAreaView} from 'react-native-safe-area-context';
import {useRoute, useNavigation, RouteProp} from '@react-navigation/native';
import {NativeStackNavigationProp} from '@react-navigation/native-stack';
import {RootStackParamList} from '../navigation/types';
import {
  AnalysisResult,
  BattingPhase,
  BiomechanicsMetric,
  RuleEvaluation,
} from '../types/contracts';
import {Colors, Spacing, Typography, BorderRadius} from '../theme';

type ResultsRoute = RouteProp<RootStackParamList, 'Results'>;
type NavProp = NativeStackNavigationProp<RootStackParamList>;

export default function ResultsScreen() {
  const route = useRoute<ResultsRoute>();
  const navigation = useNavigation<NavProp>();
  const {result} = route.params;

  return (
    <SafeAreaView style={styles.container}>
      <ScrollView contentContainerStyle={styles.scrollContent}>
        {/* Pipeline Mode Tag */}
        <View
          style={[
            styles.modeTag,
            {
              backgroundColor:
                result.inference_mode === 'MOCK'
                  ? Colors.modeMock
                  : Colors.modeProduction,
            },
          ]}>
          <Text style={styles.modeTagText}>
            {result.inference_mode === 'MOCK'
              ? '🔬 MOCK TEST ENVIRONMENT'
              : '⚡ PRODUCTION GPU INFERENCE'}
          </Text>
        </View>

        {/* 1. Shot Recognition Result */}
        <ShotRecognitionCard shotResult={result.shot_result} />

        {/* 2. 5-Phase Temporal Segmentation */}
        <PhaseSegmentationCard phases={result.phase_segmentation.phases} />

        {/* 3. 2D Biomechanical Analysis */}
        <BiomechanicsCard
          metrics={result.biomechanics.metrics}
          notice={result.biomechanics.dimensionality_notice}
        />

        {/* 4. Posture Technique Rules Evaluation */}
        <TechniqueAssessmentCard
          evaluations={result.assessment.rule_evaluations}
          disclaimer={result.assessment.technique_score_disclaimer}
        />

        {/* 5. AI Coach Feedback */}
        <CoachingFeedbackCard feedback={result.feedback} />

        {/* Action Button */}
        <TouchableOpacity
          style={styles.doneButton}
          onPress={() => navigation.navigate('MainTabs')}>
          <Text style={styles.doneButtonText}>Done / Record Another Shot</Text>
        </TouchableOpacity>
      </ScrollView>
    </SafeAreaView>
  );
}

function ShotRecognitionCard({shotResult}: {shotResult: AnalysisResult['shot_result']}) {
  const isAbstain = shotResult.status === 'ABSTAIN';

  return (
    <View style={styles.card}>
      <Text style={styles.cardHeader}>1. Shot Recognition</Text>
      {isAbstain ? (
        <View style={styles.abstainContainer}>
          <Text style={styles.abstainTitle}>⚠️ Prediction Abstained / Uncertain</Text>
          <Text style={styles.abstainReason}>Reason: {shotResult.abstain_reason}</Text>
          {shotResult.abstain_detail && (
            <Text style={styles.abstainDetail}>{shotResult.abstain_detail}</Text>
          )}
        </View>
      ) : (
        <View style={styles.recognizedBox}>
          <Text style={styles.shotTitle}>{shotResult.display_name}</Text>
          <Text style={styles.confidenceText}>
            Confidence: {((shotResult.confidence || 0) * 100).toFixed(1)}%
          </Text>
        </View>
      )}

      <View style={styles.coverageRow}>
        <Text style={styles.coverageLabel}>Training Coverage Status:</Text>
        <Text
          style={[
            styles.coverageValue,
            {
              color:
                shotResult.coverage_status === 'WELL_REPRESENTED'
                  ? Colors.success
                  : Colors.warning,
            },
          ]}>
          {shotResult.coverage_status.replace(/_/g, ' ')}
        </Text>
      </View>
    </View>
  );
}

function PhaseSegmentationCard({phases}: {phases: BattingPhase[]}) {
  return (
    <View style={styles.card}>
      <Text style={styles.cardHeader}>2. Batting Phase Segmentation</Text>
      <Text style={styles.caveatNotice}>
        * Proxy-estimated boundaries. Ball and bat contact not tracked.
      </Text>
      <View style={styles.phaseTimeline}>
        {phases.map((phase, idx) => (
          <View key={phase.phase_name} style={styles.phaseItem}>
            <View style={styles.phaseBullet} />
            <View style={styles.phaseDetails}>
              <Text style={styles.phaseNameText}>{phase.phase_name.replace(/_/g, ' ')}</Text>
              <Text style={styles.phaseTimeText}>
                {phase.start_timestamp_ms.toFixed(0)}ms → {phase.end_timestamp_ms.toFixed(0)}ms
                ({((phase.phase_confidence || 0) * 100).toFixed(0)}% conf)
              </Text>
            </View>
          </View>
        ))}
      </View>
    </View>
  );
}

function BiomechanicsCard({
  metrics,
  notice,
}: {
  metrics: BiomechanicsMetric[];
  notice: string;
}) {
  return (
    <View style={styles.card}>
      <Text style={styles.cardHeader}>3. Biomechanical Metrics</Text>
      <View style={styles.noticeCallout}>
        <Text style={styles.noticeCalloutText}>🔬 {notice}</Text>
      </View>
      {metrics.map(m => (
        <View key={m.metric_id} style={styles.metricRow}>
          <View style={styles.metricLeft}>
            <Text style={styles.metricName}>{m.display_name}</Text>
            <Text style={styles.metricClass}>
              {m.dimensionality_class} • {m.phase_measured}
            </Text>
          </View>
          <Text style={styles.metricValue}>
            {m.valid && m.value !== null ? `${m.value.toFixed(1)} ${m.unit}` : 'N/A'}
          </Text>
        </View>
      ))}
    </View>
  );
}

function TechniqueAssessmentCard({
  evaluations,
  disclaimer,
}: {
  evaluations: RuleEvaluation[];
  disclaimer: string;
}) {
  return (
    <View style={styles.card}>
      <Text style={styles.cardHeader}>4. Technique Posture Assessment</Text>
      <View style={styles.disclaimerCallout}>
        <Text style={styles.disclaimerCalloutText}>📋 {disclaimer}</Text>
      </View>
      {evaluations.map(rule => (
        <View key={rule.rule_id} style={styles.ruleEvaluationItem}>
          <View style={styles.ruleHeaderRow}>
            <Text style={styles.ruleTitle}>{rule.display_name}</Text>
            <View
              style={[
                styles.statusBadge,
                {
                  backgroundColor:
                    rule.status === 'PASS'
                      ? Colors.success
                      : rule.status === 'WARN'
                      ? Colors.warning
                      : Colors.error,
                },
              ]}>
              <Text style={styles.statusBadgeText}>{rule.status}</Text>
            </View>
          </View>
          <View style={styles.unvalidatedPill}>
            <Text style={styles.unvalidatedPillText}>
              {rule.validation_status.replace(/_/g, ' ')}
            </Text>
          </View>
          <Text style={styles.ruleSource}>Source: {rule.source_reference}</Text>
        </View>
      ))}
    </View>
  );
}

function CoachingFeedbackCard({feedback}: {feedback: AnalysisResult['feedback']}) {
  const isFallback = feedback.feedback_mode === 'DETERMINISTIC_RULE_FALLBACK';

  return (
    <View style={styles.card}>
      <Text style={styles.cardHeader}>5. AI Coaching Feedback</Text>
      <View
        style={[
          styles.feedbackModePill,
          {backgroundColor: isFallback ? Colors.abstain : Colors.primary},
        ]}>
        <Text style={styles.feedbackModePillText}>
          {isFallback ? '⚙️ Deterministic Rule Fallback' : '✨ Google Gemini Coaching'}
        </Text>
      </View>
      {isFallback && feedback.fallback_reason && (
        <Text style={styles.fallbackDetail}>Fallback Reason: {feedback.fallback_reason}</Text>
      )}

      <Text style={styles.summaryText}>{feedback.summary}</Text>

      {feedback.strengths.length > 0 && (
        <View style={styles.pointsGroup}>
          <Text style={styles.groupHeading}>Technique Strengths:</Text>
          {feedback.strengths.map((s, idx) => (
            <Text key={idx} style={styles.pointLine}>
              • {s}
            </Text>
          ))}
        </View>
      )}

      {feedback.areas_for_improvement.length > 0 && (
        <View style={styles.pointsGroup}>
          <Text style={styles.groupHeading}>Focus Areas:</Text>
          {feedback.areas_for_improvement.map((a, idx) => (
            <Text key={idx} style={styles.pointLine}>
              • {a}
            </Text>
          ))}
        </View>
      )}

      <View style={styles.footerDisclaimer}>
        <Text style={styles.footerDisclaimerText}>
          {feedback.unvalidated_rules_disclaimer}
        </Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {flex: 1, backgroundColor: Colors.background},
  scrollContent: {padding: Spacing.md, paddingBottom: Spacing.xxl},
  modeTag: {
    paddingVertical: Spacing.xs,
    paddingHorizontal: Spacing.md,
    borderRadius: BorderRadius.round,
    alignSelf: 'center',
    marginBottom: Spacing.md,
  },
  modeTagText: {
    color: Colors.textOnPrimary,
    fontSize: Typography.fontSizeXS,
    fontWeight: Typography.fontWeightBold,
    letterSpacing: 0.5,
  },
  card: {
    backgroundColor: Colors.surface,
    borderRadius: BorderRadius.lg,
    padding: Spacing.md,
    marginBottom: Spacing.md,
    shadowColor: '#000',
    shadowOffset: {width: 0, height: 2},
    shadowOpacity: 0.05,
    shadowRadius: 4,
    elevation: 2,
  },
  cardHeader: {
    fontSize: Typography.fontSizeLG,
    fontWeight: Typography.fontWeightBold,
    color: Colors.primaryDark,
    marginBottom: Spacing.sm,
  },
  abstainContainer: {
    backgroundColor: '#FFEBEE',
    borderRadius: BorderRadius.md,
    padding: Spacing.md,
    borderLeftWidth: 4,
    borderLeftColor: Colors.error,
  },
  abstainTitle: {fontWeight: Typography.fontWeightBold, color: Colors.error, fontSize: Typography.fontSizeMD},
  abstainReason: {marginTop: 4, color: Colors.textPrimary, fontSize: Typography.fontSizeSM},
  abstainDetail: {marginTop: 2, color: Colors.textSecondary, fontSize: Typography.fontSizeXS},
  recognizedBox: {marginBottom: Spacing.xs},
  shotTitle: {fontSize: Typography.fontSizeXL, fontWeight: Typography.fontWeightBold, color: Colors.textPrimary},
  confidenceText: {fontSize: Typography.fontSizeMD, color: Colors.primary, fontWeight: Typography.fontWeightMedium, marginTop: 2},
  coverageRow: {flexDirection: 'row', alignItems: 'center', marginTop: Spacing.sm},
  coverageLabel: {fontSize: Typography.fontSizeXS, color: Colors.textSecondary, marginRight: 6},
  coverageValue: {fontSize: Typography.fontSizeXS, fontWeight: Typography.fontWeightBold},
  caveatNotice: {fontSize: Typography.fontSizeXS, color: Colors.textSecondary, fontStyle: 'italic', marginBottom: Spacing.sm},
  phaseTimeline: {paddingLeft: Spacing.xs},
  phaseItem: {flexDirection: 'row', alignItems: 'flex-start', marginBottom: Spacing.sm},
  phaseBullet: {width: 10, height: 10, borderRadius: 5, backgroundColor: Colors.primary, marginTop: 4, marginRight: Spacing.sm},
  phaseDetails: {flex: 1},
  phaseNameText: {fontSize: Typography.fontSizeSM, fontWeight: Typography.fontWeightSemibold, color: Colors.textPrimary},
  phaseTimeText: {fontSize: Typography.fontSizeXS, color: Colors.textSecondary},
  noticeCallout: {
    backgroundColor: '#E1F5FE',
    borderRadius: BorderRadius.sm,
    padding: Spacing.sm,
    marginBottom: Spacing.sm,
    borderLeftWidth: 3,
    borderLeftColor: '#0288D1',
  },
  noticeCalloutText: {fontSize: Typography.fontSizeXS, color: '#01579B', lineHeight: 16},
  metricRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingVertical: Spacing.xs,
    borderBottomWidth: 1,
    borderBottomColor: '#F0F0F0',
  },
  metricLeft: {flex: 1},
  metricName: {fontSize: Typography.fontSizeSM, fontWeight: Typography.fontWeightMedium, color: Colors.textPrimary},
  metricClass: {fontSize: 10, color: Colors.textSecondary, marginTop: 2},
  metricValue: {fontSize: Typography.fontSizeMD, fontWeight: Typography.fontWeightBold, color: Colors.primary},
  disclaimerCallout: {
    backgroundColor: '#FFF8E1',
    borderRadius: BorderRadius.sm,
    padding: Spacing.sm,
    marginBottom: Spacing.sm,
    borderLeftWidth: 3,
    borderLeftColor: Colors.unvalidated,
  },
  disclaimerCalloutText: {fontSize: Typography.fontSizeXS, color: '#E65100', lineHeight: 16},
  ruleEvaluationItem: {paddingVertical: Spacing.xs, borderBottomWidth: 1, borderBottomColor: '#F0F0F0'},
  ruleHeaderRow: {flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center'},
  ruleTitle: {fontSize: Typography.fontSizeSM, fontWeight: Typography.fontWeightMedium, color: Colors.textPrimary, flex: 1},
  statusBadge: {paddingHorizontal: 8, paddingVertical: 2, borderRadius: 4},
  statusBadgeText: {color: 'white', fontSize: 10, fontWeight: Typography.fontWeightBold},
  unvalidatedPill: {
    backgroundColor: '#FFF3E0',
    alignSelf: 'flex-start',
    paddingHorizontal: 6,
    paddingVertical: 1,
    borderRadius: 3,
    marginTop: 4,
  },
  unvalidatedPillText: {color: Colors.unvalidated, fontSize: 9, fontWeight: Typography.fontWeightBold},
  ruleSource: {fontSize: 10, color: Colors.textSecondary, marginTop: 2},
  feedbackModePill: {
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: BorderRadius.sm,
    alignSelf: 'flex-start',
    marginBottom: Spacing.sm,
  },
  feedbackModePillText: {color: 'white', fontSize: Typography.fontSizeXS, fontWeight: Typography.fontWeightBold},
  fallbackDetail: {fontSize: Typography.fontSizeXS, color: Colors.textSecondary, marginBottom: Spacing.xs, fontStyle: 'italic'},
  summaryText: {fontSize: Typography.fontSizeMD, color: Colors.textPrimary, lineHeight: 22, marginBottom: Spacing.sm},
  pointsGroup: {marginTop: Spacing.xs, marginBottom: Spacing.xs},
  groupHeading: {fontSize: Typography.fontSizeSM, fontWeight: Typography.fontWeightBold, color: Colors.textPrimary, marginBottom: 2},
  pointLine: {fontSize: Typography.fontSizeSM, color: Colors.textSecondary, marginLeft: Spacing.xs, lineHeight: 18},
  footerDisclaimer: {
    marginTop: Spacing.md,
    paddingTop: Spacing.sm,
    borderTopWidth: 1,
    borderTopColor: Colors.border,
  },
  footerDisclaimerText: {fontSize: 10, color: Colors.textSecondary, fontStyle: 'italic', textAlign: 'center'},
  doneButton: {
    backgroundColor: Colors.primary,
    borderRadius: BorderRadius.lg,
    paddingVertical: Spacing.md,
    alignItems: 'center',
    marginVertical: Spacing.lg,
  },
  doneButtonText: {color: Colors.textOnPrimary, fontSize: Typography.fontSizeLG, fontWeight: Typography.fontWeightBold},
});

