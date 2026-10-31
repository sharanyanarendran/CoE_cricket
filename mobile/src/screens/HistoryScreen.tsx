/**
 * HistoryScreen — Displays past batting session records.
 */

import React from 'react';
import {View, Text, StyleSheet} from 'react-native';
import {SafeAreaView} from 'react-native-safe-area-context';
import {Colors, Spacing, Typography} from '../theme';

export default function HistoryScreen() {
  return (
    <SafeAreaView style={styles.container}>
      <View style={styles.content}>
        <Text style={styles.title}>Batting History</Text>
        <Text style={styles.subtitle}>
          Recorded session logs and previous posture evaluations will appear here.
        </Text>
        <View style={styles.noticeBox}>
          <Text style={styles.noticeText}>
            ℹ️ Current backend uses an in-memory job store. Past session history resets on server restart.
          </Text>
        </View>
      </View>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {flex: 1, backgroundColor: Colors.background},
  content: {flex: 1, padding: Spacing.lg, justifyContent: 'center', alignItems: 'center'},
  title: {fontSize: Typography.fontSizeXL, fontWeight: Typography.fontWeightBold, color: Colors.primaryDark},
  subtitle: {fontSize: Typography.fontSizeMD, color: Colors.textSecondary, textAlign: 'center', marginTop: Spacing.sm},
  noticeBox: {marginTop: Spacing.xl, padding: Spacing.md, backgroundColor: '#FFF9C4', borderRadius: 8},
  noticeText: {fontSize: Typography.fontSizeXS, color: '#F57F17', textAlign: 'center'},
});

