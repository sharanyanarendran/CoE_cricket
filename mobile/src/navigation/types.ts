/**
 * Navigation type definitions for CricLens.
 */
import type {NativeStackScreenProps} from '@react-navigation/native-stack';
import type {BottomTabScreenProps} from '@react-navigation/bottom-tabs';
import {AnalysisResult} from '../types/contracts';

export type RootStackParamList = {
  MainTabs: undefined;
  Analysis: {jobId: string};
  Results: {result: AnalysisResult};
};

export type MainTabParamList = {
  Record: undefined;
  History: undefined;
  Settings: undefined;
};

export type CameraScreenProps = NativeStackScreenProps<RootStackParamList, 'MainTabs'>;
export type AnalysisScreenProps = NativeStackScreenProps<RootStackParamList, 'Analysis'>;
export type ResultsScreenProps = NativeStackScreenProps<RootStackParamList, 'Results'>;

